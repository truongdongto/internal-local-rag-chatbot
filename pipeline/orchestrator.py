"""Main Pipeline Orchestrator - Complete Chatbot Pipeline"""

import logging
from typing import List, Dict, Any
from config import settings

from pipeline.pdf_loader import PDFTextLoader
from pipeline.word_loader import WordDocumentLoader
from pipeline.html_loader import HTMLPageLoader
from pipeline.chunking import ParentChildChunkingPipeline
from pipeline.storage import VectorDatabaseManager
from pipeline.retrieval import (
    QueryOptimizer,
    HybridRetriever,
    Reranker,
    ContextFetcher
)
from pipeline.llm_generation import LLMGenerator, ResponsePostProcessor
from pipeline.guardrails import (
    InputGuardrails,
    OutputGuardrails,
    ResponseEvaluator,
    AuditLog
)

logger = logging.getLogger(__name__)


class ChatbotPipeline:
    """Complete end-to-end chatbot pipeline"""
    
    def __init__(
        self,
        redis_host: str = 'localhost',
        redis_port: int = 6379,
        llm_model: str = None,
        num_gpu: int = None,
        clear_on_startup: bool = True
    ):
        """
        Initialize complete pipeline
        
        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            llm_model: GGUF model (mistral, neural-chat, orca-mini, qwen, phind)
            num_gpu: GPU layers for acceleration (0 = CPU only, 1 = MPS on mac)
            clear_on_startup: If True (default, keeps the current behavior),
                              Set to False if you want to keep data ingested from previous runs (production).
        """
        
        # Data loaders
        self.pdf_loader = PDFTextLoader()
        self.word_loader = WordDocumentLoader()
        self.html_loader = HTMLPageLoader()
        
        # Processing
        self.chunker = ParentChildChunkingPipeline()
        
        # Storage & Retrieval
        try:
            self.vector_db = VectorDatabaseManager(
                redis_host=redis_host,
                redis_port=redis_port
            )
        except ValueError as e:
            if not clear_on_startup:
                raise
            logger.warning(f"Vector DB dimension mismatch during initialization, automatically deleting the old collection and retrying: {e}")
            import chromadb as _chromadb
            _chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR).delete_collection(name="child_chunks")
            self.vector_db = VectorDatabaseManager(
                redis_host=redis_host,
                redis_port=redis_port
            )
        
        self.query_optimizer = QueryOptimizer()
        self.reranker = Reranker()
        self.context_fetcher = ContextFetcher(self.vector_db)
        
        # Generation
        effective_model = llm_model or getattr(settings, 'LLM_MODEL', 'mistral')
        effective_num_gpu = num_gpu if num_gpu is not None else getattr(settings, 'LLM_NUM_GPU', 0)

        self.llm_generator = LLMGenerator(
            model_name=effective_model,
            num_gpu=effective_num_gpu
        )
        self.post_processor = ResponsePostProcessor()
        
        # Guardrails
        self.input_guardrails = InputGuardrails()
        self.output_guardrails = OutputGuardrails()
        self.evaluator = ResponseEvaluator()
        self.audit_log = AuditLog()

        if clear_on_startup:
            self.clear_vector_db()
            logger.info("Vector Database cleared")

        if getattr(settings, 'AUTO_INGEST_ON_START', False):
            try:
                self._auto_ingest_from_settings()
            except Exception:
                logger.exception("Auto-ingest failed during initialization")
        else:
            logger.debug("AUTO_INGEST_ON_START is False, skipping auto-ingest on startup")

        self.hybrid_retriever = HybridRetriever(self.vector_db)
        
        logger.info("ChatBot Pipeline initialized successfully")
    
    def _auto_ingest_from_settings(self):
        """Auto-ingest files/URLs specified via environment (.env/settings)."""
        try:
            pdf_paths = [p.strip() for p in getattr(settings, 'INGEST_PDF_PATHS', '').split(',') if p.strip()]
            docx_paths = [p.strip() for p in getattr(settings, 'INGEST_DOCX_PATHS', '').split(',') if p.strip()]
            html_paths = [p.strip() for p in getattr(settings, 'INGEST_HTML_PATHS', '').split(',') if p.strip()]
            urls = [u.strip() for u in getattr(settings, 'INGEST_URLS', '').split(',') if u.strip()]

            total = len(pdf_paths) + len(docx_paths) + len(html_paths) + len(urls)
            if total == 0:
                logger.debug("No auto-ingest paths/urls found in settings")
                return

            logger.info(f"Auto-ingest starting: PDFs={len(pdf_paths)} DOCX={len(docx_paths)} HTML_FILES={len(html_paths)} URLS={len(urls)}")

            for p in pdf_paths:
                try:
                    self.ingest_pdf(p)
                except Exception:
                    logger.exception(f"Failed to auto-ingest PDF: {p}")

            for p in docx_paths:
                try:
                    self.ingest_word(p)
                except Exception:
                    logger.exception(f"Failed to auto-ingest DOCX: {p}")

            for p in html_paths:
                try:
                    self.ingest_html(p, from_url=False)
                except Exception:
                    logger.exception(f"Failed to auto-ingest HTML file: {p}")

            for u in urls:
                try:
                    self.ingest_html(u, from_url=True)
                except Exception:
                    logger.exception(f"Failed to auto-ingest URL: {u}")

            logger.info("Auto-ingest completed")

        except Exception as e:
            logger.error(f"Error during auto-ingest: {e}")

    # ==================== INGESTION PHASE ====================
    
    def ingest_pdf(self, file_path: str) -> int:
        """Ingest PDF file"""
        try:
            logger.info(f"Ingesting PDF: {file_path}")
            
            documents = self.pdf_loader.load(file_path)
            return self._process_documents(documents)
        
        except Exception as e:
            logger.error(f"Error ingesting PDF {file_path}: {e}")
            return 0
    
    def ingest_word(self, file_path: str) -> int:
        """Ingest Word document"""
        try:
            logger.info(f"Ingesting Word document: {file_path}")
            
            documents = self.word_loader.load(file_path)
            return self._process_documents(documents)
        
        except Exception as e:
            logger.error(f"Error ingesting Word document {file_path}: {e}")
            return 0
    
    def ingest_html(self, source: str, from_url: bool = False) -> int:
        """Ingest HTML (file or URL)"""
        try:
            if from_url:
                logger.info(f"Ingesting URL: {source}")
                documents = self.html_loader.load_from_url(source)
            else:
                logger.info(f"Ingesting HTML file: {source}")
                documents = self.html_loader.load_from_file(source)
            
            return self._process_documents(documents)
        
        except Exception as e:
            logger.error(f"Error ingesting HTML: {e}")
            return 0
    
    def _process_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Process documents through chunking and storage"""
        if not documents:
            logger.warning("No documents to process")
            return 0
        
        try:
            # Chunk documents
            chunking_result = self.chunker.chunk_documents(documents)
            
            # Store in vector DB + Redis
            result = self.vector_db.add_chunks(chunking_result)
            
            total_added = result['child_chunks_added'] + result['parent_chunks_added']
            logger.info(f"Successfully processed {total_added} chunks")
            
            if result['child_chunks_added'] > 0 and hasattr(self, 'hybrid_retriever'):
                self.hybrid_retriever.rebuild_bm25_index()
            
            return result['child_chunks_added']
        
        except Exception as e:
            logger.error(f"Error processing documents: {e}")
            return 0
    
    # ==================== QUERY PHASE ====================
    
    def query(
        self,
        user_question: str,
        conversation_history: List[Dict[str, str]] = None,
        user_id: str = None
    ) -> Dict[str, Any]:
        """
        Complete query processing pipeline
        
        Args:
            user_question: User's question
            conversation_history: Previous messages for context. Used by QueryOptimizer to rewrite follow-up questions
            user_id: User identifier for logging
        
        Returns: {
            'answer': str,
            'sources': [str],
            'confidence': float,
            'quality_metrics': {...},
            'execution_details': {...}
        }
        """
        
        try:
            # ===== GUARDRAILS: Input Validation =====
            is_valid, sanitized_query, input_violations = self.input_guardrails.validate(user_question)
            
            if not is_valid:
                return {
                    'answer': "I cannot process this request. Please rephrase your question.",
                    'sources': [],
                    'confidence': 0.0,
                    'quality_metrics': {},
                    'overall_quality_score': 0.0,
                    'execution_details': {'stage': 'input_validation'},
                    'error': 'Input validation failed',
                    'violations': input_violations
                }
            
            # ===== QUERY OPTIMIZATION =====
            optimized_queries = self.query_optimizer.optimize(
                sanitized_query,
                conversation_history
            )

            if not optimized_queries:
                optimized_queries = [sanitized_query]

            logger.info(f"Optimized query into {len(optimized_queries)} queries")

            if len(optimized_queries) == 1:
                main_query = optimized_queries[0]
            else:
                main_query = sanitized_query
            
            # ===== HYBRID RETRIEVAL =====
            raw_results = self.hybrid_retriever.search_multi(
                optimized_queries,
                top_k_dense=10,
                top_k_sparse=10,
            )
            
            if not raw_results:
                return {
                    'answer': "I apologize, but I could not find this information within our internal knowledge base.",
                    'sources': [],
                    'confidence': 0.0,
                    'quality_metrics': {'num_sources_used': 0},
                    'overall_quality_score': 0.0,
                    'execution_details': {'retrieved_results': 0}
                }
            
            # ===== RERANKING =====
            reranked_results = self.reranker.rerank(
                main_query,
                raw_results,
                top_k=settings.TOP_K_RESULTS
            )
            
            # ===== CONTEXT FETCHING =====
            final_results = self.context_fetcher.fetch_context(reranked_results)
            
            # ===== LLM GENERATION =====
            generation_result = self.llm_generator.generate(
                main_query,
                final_results
            )
            
            response = generation_result['response']
            sources = generation_result['sources']
            
            # ===== OUTPUT GUARDRAILS =====
            filtered_response, output_violations = self.output_guardrails.filter_output(response)
            
            # Check for prompt injection in output
            has_injection = self.output_guardrails.check_prompt_injection_in_output(filtered_response)
            if has_injection:
                output_violations['prompt_injection_in_output'] = True
            
            # Validate length
            is_length_ok, final_response = self.output_guardrails.validate_length(filtered_response)
            if not is_length_ok:
                output_violations['response_length_exceeded'] = True
            
            # ===== RESPONSE EVALUATION =====
            evaluation = self.evaluator.evaluate(
                final_response,
                final_results,
                main_query
            )
            
            # ===== POST-PROCESSING =====
            formatted_response = self.post_processor.ensure_proper_formatting(final_response)
            formatted_response = self.post_processor.add_source_summary(formatted_response, sources)
            
            # ===== AUDIT LOGGING =====
            combined_violations = {}
            if input_violations:
                combined_violations['input'] = input_violations
            if output_violations:
                combined_violations['output'] = output_violations

            self.audit_log.log_interaction(
                query=user_question,
                response=formatted_response,
                search_results=final_results,
                evaluation=evaluation,
                guardrail_violations=combined_violations,
                user_id=user_id
            )
            
            # ===== RETURN RESULT =====
            return {
                'answer': formatted_response,
                'sources': sources,
                'confidence': float(generation_result['confidence']),
                'quality_metrics': evaluation['quality_metrics'],
                'overall_quality_score': evaluation['overall_score'],
                'execution_details': {
                    'query_optimization': len(optimized_queries),
                    'hybrid_retrieval_results': len(raw_results),
                    'reranked_to': len(reranked_results),
                    'final_sources': len(final_results),
                    'has_input_violations': bool(input_violations),
                    'has_output_violations': bool(output_violations),
                    'evaluation_issues': evaluation.get('issues', [])
                }
            }
        
        except Exception as e:
            logger.error(f"Error in query pipeline: {e}", exc_info=True)
            self.audit_log.log_error("Pipeline Error", str(e), {'query': user_question})
            
            return {
                'answer': "I apologize, but I encountered an error processing your request. Please try again.",
                'sources': [],
                'confidence': 0.0,
                'quality_metrics': {},
                'overall_quality_score': 0.0,
                'execution_details': {'stage': 'error', 'error': str(e)},
                'error': str(e)
            }
    
    # ==================== UTILITY METHODS ====================
    
    def get_status(self) -> Dict[str, Any]:
        """Get pipeline status"""
        try:
            stats = self.vector_db.get_collection_stats()
            
            return {
                'status': 'operational',
                'vector_db': stats,
                'components': {
                    'data_loaders': ['PDF', 'Word', 'HTML'],
                    'chunking': 'Parent-Child Strategy',
                    'retrieval': 'Hybrid (Dense + Sparse)',
                    'reranking': 'BGE-Reranker',
                    'llm': 'Local/API based',
                    'guardrails': 'Enabled'
                }
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'components': {},
                'vector_db': {}
            }
    
    def clear_vector_db(self) -> bool:
        """Clear vector database (Chroma collection + related Redis parent/mapping data)"""
        try:
            self.vector_db.delete_collection(delete_redis_data=True)
            return True
        except Exception as e:
            logger.error(f"Error clearing vector database: {e}")
            return False