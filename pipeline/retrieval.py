"""Query Processing & Retrieval Pipeline
1. Query optimization (rewrite follow-up questions into standalone ones using conversation_history)
2. Hybrid search (Dense + Sparse/BM25)
3. Result merging
4. Reranking
5. Context fetching
"""

import logging
from typing import List, Dict, Any
import re
from config import settings

import torch
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder
import chromadb
from rank_bm25 import BM25Okapi

from pipeline.storage import VectorDatabaseManager

logger = logging.getLogger(__name__)


class QueryOptimizer:
    """
    Query optimization - uses a local LLM to:
    1. Rewrite follow-up questions into standalone questions, based on conversation_history
    2. Split questions that combine multiple parts (joined by "and"/"or") into
       separate sub-questions

    The LLM is only actually called when there's a signal that optimization would
    add value (there is conversation_history OR the question shows signs of being
    a multi-part question) - this avoids an extra LLM call for every simple,
    standalone question.
    """
    
    OPTIMIZATION_PROMPT = """You are a query optimization assistant. Your task is to:

1. If the question has conversation context, expand it to be self-contained
2. If the question has multiple parts separated by "and", "or", split them into separate queries
3. Clarify ambiguous terms
4. Add relevant context if needed
5. Keep the original intent

Input question: {question}
Conversation context: {context}

Output format:
- If single query: Return just the optimized query
- If multiple queries: Return as JSON list ["query1", "query2", ...]

Optimized query/queris:"""

    MULTI_PART_PATTERN = re.compile(r'\s+(?:and|or|also|moreover|futhermore|nor|otherwise)\s+', flags=re.IGNORECASE)
    
    def __init__(self):
        """
        Initialize with local model from Ollama
        """

        try:
            model_for_optimize = settings.LLM_FOR_OPTIMIZATION
            self.optimizing_llm = ChatOllama(
                model = model_for_optimize,
                num_predict=-2,
                temperature=0.9,
            )
            self.use_ollama = True
            logger.info(f'Using local {model_for_optimize} for query optimization')
        except Exception as e:
            self.use_ollama = False
            logger.warning(f"Ollama not available for query optimization, will skip the optimization step: {e}")
    
    def optimize(self, question: str, conversation_history: List[Dict] = None) -> List[str]:
        """
        Optimize questions and split if needed

        Returns: List of optimized queries
        """
        try:
            has_context = bool(conversation_history)
            has_multiple_parts = bool(self.MULTI_PART_PATTERN.search(question))

            if not has_context and not has_multiple_parts:
                return [question]

            if not self.use_ollama:
                logger.warning("Ollama not available, using the original question instead of optimizing")
                return [question]

            # Build context from conversation
            context = self._build_context(conversation_history)
            
            # Prepare prompt
            prompt = self.OPTIMIZATION_PROMPT.format(
                question=question,
                context=context
            )
            
            response = self._optimize_with_llm(prompt)
            queries = self._parse_response(response)

            if not queries:
                return [question]
            
            logger.info(f"Optimized query into {len(queries)} queries:\n{queries}")
            return queries
            
        except Exception as e:
            logger.error(f"Error optimizing query: {e}")
            return [question]
    
    def _build_context(self, conversation_history: List[Dict] = None) -> str:
        """Build context from conversation history"""
        if not conversation_history:
            return "No previous context"
        
        context_parts = []
        for msg in conversation_history[-3:]:  # Last 3 messages
            role = msg.get('role', '')
            content = msg.get('content', '')[:100]  # First 100 chars
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def _optimize_with_llm(self, prompt: str) -> str:
        """Optimize using local llm"""
        try:
            response = self.optimizing_llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            logger.warning(f"Ollama error: {e}")
            return ""
    
    def _parse_response(self, response: str) -> List[str]:
        """Parse response to extract queries"""
        if not response:
            return []
        
        # Check if it's a JSON list
        try:
            if '[' in response and ']' in response:
                import json
                json_str = response[response.find('['):response.rfind(']')+1]
                return json.loads(json_str)
        except Exception:
            pass
        
        # Split by common delimiters if multiple queries
        if self.MULTI_PART_PATTERN.search(response):
            queries = self.MULTI_PART_PATTERN.split(response)
            return [q.strip() for q in queries if q.strip()]
        
        # Return as single query
        return [response.strip()]


class BM25Retriever:
    """Sparse retrieval using BM25"""
    
    def __init__(self):
        """Initialize BM25"""
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.child_collection = self.client.get_or_create_collection(name="child_chunks")
        self.bm25_index = None
        self.documents = []
        self.doc_ids = []
        self.doc_metadatas = []
        
        # Initialize BM25 index
        self._build_index()

    def rebuild_index(self):
        """
        Rebuild the BM25 index from the data currently stored in Chroma.
        """
        logger.info("Rebuilding BM25 index...")
        self._build_index()
    
    def _build_index(self):
        """Build BM25 index from stored documents"""
        try:
            all_docs = self.child_collection.get(include=["documents", "metadatas"])
            
            if not all_docs or not all_docs['documents']:
                logger.warning("No documents found for BM25 indexing")
                return
            
            self.documents = all_docs['documents']
            self.doc_ids = all_docs['ids']
            self.doc_metadatas = all_docs.get('metadatas') or [{} for _ in self.documents]
            
            # Tokenize documents
            tokenized_docs = [doc.split() for doc in self.documents]
            
            # Build BM25
            self.bm25_index = BM25Okapi(tokenized_docs)
            
            logger.info(f"BM25 index built with {len(self.documents)} documents")
        except Exception as e:
            logger.error(f"Error building BM25 index: {e}")
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search using BM25"""
        try:
            if not self.bm25_index:
                logger.warning("BM25 index not initialized")
                return []
            
            # Tokenize query
            query_tokens = query.split()
            
            # Get scores
            scores = self.bm25_index.get_scores(query_tokens)
            
            # Get top k
            top_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:top_k]
            
            results = []
            for idx in top_indices:
                if scores[idx] > 0:
                    metadata = self.doc_metadatas[idx] if idx < len(self.doc_metadatas) else {}
                    results.append({
                        'id': self.doc_ids[idx],
                        'content': self.documents[idx],
                        'score': float(scores[idx]),
                        'metadata': metadata,
                        'parent_id': (metadata or {}).get('parent_id', '')
                    })
            
            return results
        except Exception as e:
            logger.error(f"Error in BM25 search: {e}")
            return []


class HybridRetriever:
    """Hybrid search: Dense + Sparse"""
    
    def __init__(self, vector_db_manager: VectorDatabaseManager):
        """
        Args:
            vector_db_manager: VectorDatabaseManager instance
        """
        self.vector_db = vector_db_manager
        self.bm25_retriever = BM25Retriever()

    def rebuild_bm25_index(self):
        """Call this after every new document is added to the vector DB to keep the BM25 index in sync."""
        self.bm25_retriever.rebuild_index()
    
    def search(
        self,
        query: str,
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search: Dense + Sparse, merge results
        """
        try:
            # Dense retrieval (vector search)
            dense_results = self.vector_db.search(query, top_k=top_k_dense)
            
            # Sparse retrieval (BM25)
            sparse_results = self.bm25_retriever.search(query, top_k=top_k_sparse)
            
            # Merge results
            merged = self._merge_results(dense_results, sparse_results, top_k_dense + top_k_sparse)
            
            logger.info(
                f"Hybrid search: {len(dense_results)} dense + {len(sparse_results)} sparse. "
                f"Taken {len(merged)} merged results"
            )
            
            return merged
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            return []

    def search_multi(
        self,
        queries: List[str],
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search for MULTIPLE sub-questions at once, then merges the
        results by child_id - keeping the highest combined_score across sub-questions
        for each chunk. If there is only one question, behavior is equivalent to
        search().

        Returns: k dense and k sparse merged results across all sub-questions
        """
        if not queries:
            return []
        if len(queries) == 1:
            return self.search(queries[0], top_k_dense, top_k_sparse)

        try:
            combined: Dict[str, Dict[str, Any]] = {}
            for q in queries:
                results = self.search(q, top_k_dense, top_k_sparse)
                for r in results:
                    child_id = r.get('child_id', r.get('id', ''))
                    existing = combined.get(child_id)
                    if existing is None or r.get('combined_score', 0) > existing.get('combined_score', 0):
                        combined[child_id] = r

            merged_sorted = sorted(
                combined.values(),
                key=lambda x: x.get('combined_score', 0),
                reverse=True
            )[:top_k_dense + top_k_sparse]

            logger.info(
                f"Multi-query hybrid search: {len(queries)} sub-questions -> {len(merged_sorted)} merged results"
            )
            return merged_sorted

        except Exception as e:
            logger.error(f"Error in multi-query hybrid search: {e}")
            return []
    
    def _merge_results(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """Merge dense and sparse results"""
        merged_dict = {}

        for idx, result in enumerate(dense_results):
            child_id = result.get('child_id', result.get('id', ''))
            dense_score = result.get('similarity_score', 0)
            merged_dict[child_id] = {
                **result,
                'dense_rank': idx,
                'dense_score': dense_score,
                'combined_score': dense_score * 0.6
            }

        for idx, result in enumerate(sparse_results):
            child_id = result.get('id', '')

            if child_id in merged_dict:
                # Update existing (found by both dense and sparse search)
                merged_dict[child_id]['sparse_rank'] = idx
                merged_dict[child_id]['sparse_score'] = result.get('score', 0)
                merged_dict[child_id]['combined_score'] = (
                    merged_dict[child_id]['dense_score'] * 0.6 +
                    (result.get('score', 0) / 100) * 0.4  # Normalize BM25 score
                )
            else:
                # New result (sparse-only)
                merged_dict[child_id] = {
                    **result,
                    'sparse_rank': idx,
                    'sparse_score': result.get('score', 0),
                    'combined_score': (result.get('score', 0) / 100) * 0.4
                }
        
        # Sort by combined score and return top k
        sorted_results = sorted(
            merged_dict.values(),
            key=lambda x: x.get('combined_score', 0),
            reverse=True
        )[:top_k]
        
        return sorted_results


class Reranker:
    """Rerank results using BGE-Reranker"""
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        batch_size: int = 8,
        max_length: int = 512
    ):
        """
        Args:
            model_name: reranker model (default BAAI/bge-reranker-large)
            batch_size: batch size used for predict(). Defaults 8
            max_length: max token limit per (query, content) pair, to avoid overly
                long sequences causing a memory spike when a content chunk is large.
        """
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length)
        logger.info(f"Reranker initialized: {model_name} (batch_size={batch_size}, max_length={max_length})")
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rerank results to get the top 3-5 most relevant

        Returns: Top k reranked results
        """
        try:
            if not results:
                return []
            
            # Prepare pairs for reranker
            pairs = []
            for result in results:
                content = result.get('child_content', result.get('content', ''))
                pairs.append([query, content])
            
            # Score with reranker, automatically retrying with a smaller batch / falling back to CPU if OOM
            scores = self._predict(pairs)
            
            # Add scores to results
            for result, score in zip(results, scores):
                result['rerank_score'] = float(score)
            
            # Sort and return top k
            reranked = sorted(
                results,
                key=lambda x: x['rerank_score'],
                reverse=True
            )[:top_k]
            
            logger.info(f"Reranked {len(results)} results to top {len(reranked)}")
            return reranked
            
        except Exception as e:
            logger.error(f"Error in reranking: {e}")
            return results[:top_k]

    def _predict(self, pairs: List[List[str]]):
        """
        Run CrossEncoder.predict() with an automatic recovery for OOM error
        """
        try:
            return self.model.predict(pairs, batch_size=self.batch_size)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise

            logger.warning(f"MPS out of memory while reranking (batch_size={self.batch_size}), retrying with a smaller batch: {e}")
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            try:
                return self.model.predict(pairs, batch_size=1)
            except RuntimeError as e2:
                if "out of memory" not in str(e2).lower():
                    raise
                logger.warning("Still OOM on MPS even with batch_size=1, moving the reranker to CPU for this call")
                original_device = next(self.model.model.parameters()).device
                self.model.model.to("cpu")
                try:
                    scores = self.model.predict(pairs, batch_size=self.batch_size, device="cpu")
                finally:
                    self.model.model.to(original_device)
                return scores


class ContextFetcher:
    """Fetch parent chunks from selected child chunks"""
    
    def __init__(self, vector_db_manager: VectorDatabaseManager):
        """
        Args:
            vector_db_manager: VectorDatabaseManager instance
        """
        self.vector_db = vector_db_manager
    
    def fetch_context(self, reranked_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Get parent chunks from reranked child chunks
        
        Returns: Results with parent chunks added
        """
        results_with_context = []
        
        for result in reranked_results:
            parent_id = result.get('parent_id', '')
            
            if parent_id:
                # Get parent from redis
                parent_data = self.vector_db.doc_store.get_parent_chunk(parent_id)
                if parent_data:
                    parent_content = parent_data.get('content', '')
                else:
                    logger.warning(f"Parent chunk not found for parent_id={parent_id}, falling back to child content")
                    parent_content = result.get('content', '')
            else:
                parent_content = result.get('parent_content', result.get('content', ''))
            
            result['parent_content'] = parent_content
            results_with_context.append(result)
        
        return results_with_context