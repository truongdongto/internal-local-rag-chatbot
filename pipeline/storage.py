"""Storage Layer - Redis Document Store + Chroma Vector DB"""

import logging
from typing import List, Dict, Any
import json

import chromadb
import redis

from config import settings
from pipeline.embeddings import LocalEmbeddingService

logger = logging.getLogger(__name__)


class RedisDocumentStore:
    """Redis store for document relationships and parent chunks"""
    
    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0):
        """
        Args:
            host: Redis host
            port: Redis port
            db: Database index
        """
        self.client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True
        )
        
        # Test connection
        try:
            self.client.ping()
            logger.info(f"Connected to Redis at {host}:{port}")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
    
    def store_parent_chunk(self, parent_id: str, parent_content: str, metadata: Dict = None) -> bool:
        """Store parent chunk content"""
        try:
            data = {
                'content': parent_content,
                'metadata': json.dumps(metadata or {})
            }
            
            # Use hash to store parent chunk
            self.client.hset(f"parent:{parent_id}", mapping=data)
            
            return True
        except Exception as e:
            logger.error(f"Error storing parent chunk: {e}")
            return False
    
    def store_child_parent_mapping(self, child_id: str, parent_id: str) -> bool:
        """Store child -> parent relationship"""
        try:
            # Set key: child_id, value: parent_id
            self.client.set(f"child:{child_id}", parent_id)
            
            # Also add to set of children for this parent (for reverse lookup)
            self.client.sadd(f"parent:{parent_id}:children", child_id)
            
            return True
        except Exception as e:
            logger.error(f"Error storing mapping: {e}")
            return False
    
    def get_parent_chunk(self, parent_id: str) -> Dict[str, Any]:
        """Get parent chunk by ID"""
        try:
            data = self.client.hgetall(f"parent:{parent_id}")
            if not data:
                return {}
            
            result = {
                'parent_id': parent_id,
                'content': data.get('content', ''),
                'metadata': json.loads(data.get('metadata', '{}'))
            }
            return result
        except Exception as e:
            logger.error(f"Error getting parent chunk: {e}")
            return {}
    
    def get_parent_id_for_child(self, child_id: str) -> str:
        """Get parent ID for a child"""
        try:
            parent_id = self.client.get(f"child:{child_id}")
            return parent_id or ""
        except Exception as e:
            logger.error(f"Error getting parent ID: {e}")
            return ""
    
    def get_children_for_parent(self, parent_id: str) -> List[str]:
        """Get all children for a parent"""
        try:
            children = self.client.smembers(f"parent:{parent_id}:children")
            return list(children)
        except Exception as e:
            logger.error(f"Error getting children: {e}")
            return []


class VectorDatabaseManager:
    """Manage vector database (Chroma) + Document Store (Redis)"""
    
    def __init__(self, redis_host: str = 'localhost', redis_port: int = 6379):
        # Vector DB
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        
        self.child_collection = self.chroma_client.get_or_create_collection(
            name="child_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Document Store
        self.doc_store = RedisDocumentStore(host=redis_host, port=redis_port)
        
        # Embedding Service
        self.embedding_service = LocalEmbeddingService(
            model_name=settings.EMBEDDING_MODEL,
            fallback_dim=settings.EMBEDDING_DIMENSION,
        )

        # Check if any embeddings exist in chromaDB previously
        try:
            existing_count = self.child_collection.count()
        except Exception:
            existing_count = 0

        if existing_count > 0:
            existing_dim = None
            try:
                peek = self.child_collection.peek(limit=1)
                if peek.get('embeddings') is not None and len(peek['embeddings']) > 0:
                    existing_dim = len(peek['embeddings'][0])
            except Exception as e:
                logger.warning(f"Could not inspect existing collection's embedding dimension: {e}")

            if existing_dim is not None and existing_dim != self.embedding_service.embedding_dim:
                raise ValueError(
                    f"Existing 'child_chunks' collection has embedding dimension "
                    f"{existing_dim}, but the current embedding model "
                    f"('{settings.EMBEDDING_MODEL}') produces dimension "
                    f"{self.embedding_service.embedding_dim}. Delete/rebuild the "
                    f"collection to switch embedding models."
                )

        logger.info("Vector + Document storage initialized")

    
    def add_chunks(self, chunking_result: Dict[str, Any]) -> Dict[str, int]:
        """
        Add parent-child chunks to ChromaDB + Redis
        
        Args:
            chunking_result: Output from ParentChildChunkingPipeline
        
        Returns: {
            'child_chunks_added': int,
            'parent_chunks_added': int
        }
        """
        parent_chunks = chunking_result['parent_chunks']
        child_chunks = chunking_result['child_chunks']
        relationships = chunking_result.get('relationships', [])
        
        # Step 1: Prepare child chunks for ChromaDB
        child_ids = []
        child_documents = []
        child_metadatas = []
        
        for chunk in child_chunks:
            child_ids.append(chunk['id'])
            child_documents.append(chunk['content'])
            
            metadata = chunk['metadata'].copy()
            metadata['parent_id'] = chunk['parent_id']
            child_metadatas.append(metadata)
        
        # Step 2: Compute embeddings FIRST, before writing anything to Redis.
        logger.info(f"Embedding {len(child_chunks)} child chunks...")
        embeddings = self.embedding_service.embed_texts(child_documents)
        
        if not embeddings:
            logger.error("Failed to compute embeddings; nothing was written to Chroma or Redis")
            return {'child_chunks_added': 0, 'parent_chunks_added': 0}
        
        # Step 3: Store parent chunks to Redis
        logger.info(f"Storing {len(parent_chunks)} parent chunks to Redis...")
        for parent_chunk in parent_chunks:
            self.doc_store.store_parent_chunk(
                parent_id=parent_chunk['id'],
                parent_content=parent_chunk['content'],
                metadata=parent_chunk['metadata']
            )
        
        # Step 4: Add child chunks to ChromaDB
        self.child_collection.add(
            ids=child_ids,
            embeddings=embeddings,
            documents=child_documents,
            metadatas=child_metadatas
        )
        
        # Step 5: Store relationships to Redis
        logger.info(f"Storing {len(relationships)} child-parent mappings to Redis...")
        for rel in relationships:
            self.doc_store.store_child_parent_mapping(
                child_id=rel['child_id'],
                parent_id=rel['parent_id']
            )
        
        logger.info(
            f"✓ Added {len(child_chunks)} child chunks to ChromaDB and {len(parent_chunks)} parent chunks to Redis"
        )
        
        return {
            'child_chunks_added': len(child_chunks),
            'parent_chunks_added': len(parent_chunks)
        }
    
    def delete_collection(self, delete_redis_data: bool = True) -> bool:
        """
        Delete collection ChromaDB and recreate empty collection when switching embedding model or re-indexing

        Args:
            delete_redis_data: True (recommend), delete both parent chunks and child-parent mapping in Redis.
        """
        try:
            self.chroma_client.delete_collection(name="child_chunks")
            logger.info("Removed Chroma collection 'child_chunks'")

            # Recreate an empty collection right away so subsequent add_chunks() calls work normally
            self.child_collection = self.chroma_client.get_or_create_collection(
                name="child_chunks",
                metadata={"hnsw:space": "cosine"}
            )

            if delete_redis_data:
                deleted_keys = 0
                for pattern in ("parent:*", "child:*"):
                    for key in self.doc_store.client.scan_iter(match=pattern):
                        self.doc_store.client.delete(key)
                        deleted_keys += 1
                logger.info(f"Removed {deleted_keys} related keys in Redis")

            return True
        except Exception as e:
            logger.error(f"Error when deleting collections: {e}")
            return False

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search child chunks and retrieve parent chunks from Redis
        
        Returns: [{
            'child_id': str,
            'child_content': str,
            'parent_id': str,
            'parent_content': str,
            'similarity_score': float,
            'metadata': dict
        }, ...]
        """
        try:
            query_embedding = self.embedding_service.embed_text(query)
            
            if not query_embedding:
                logger.warning("Failed to embed query")
                return []
            
            # Search child chunks in ChromaDB
            results = self.child_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            if not results or not results['ids'] or not results['ids'][0]:
                logger.info("No search results found")
                return []
            
            # Process results
            search_results = []
            child_ids = results['ids'][0]
            documents = results['documents'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]
            
            for idx, (child_id, child_content, metadata, distance) in enumerate(
                zip(child_ids, documents, metadatas, distances)
            ):
                parent_id = metadata.get('parent_id')
                
                # Get parent chunk from Redis
                parent_data = self.doc_store.get_parent_chunk(parent_id)
                parent_content = parent_data.get('content', '')
                
                # Convert distance to similarity
                similarity_score = 1 - distance
                
                search_results.append({
                    'child_id': child_id,
                    'child_content': child_content,
                    'parent_id': parent_id,
                    'parent_content': parent_content,
                    'similarity_score': float(similarity_score),
                    'metadata': metadata
                })
            
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            child_count = self.child_collection.count()
            
            return {
                'child_chunks': child_count,
                'vector_db_path': settings.CHROMA_PERSIST_DIR,
                'embedding_model': settings.EMBEDDING_MODEL,
                'embedding_dimension': self.embedding_service.embedding_dim
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}