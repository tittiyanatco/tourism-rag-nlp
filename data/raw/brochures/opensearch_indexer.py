"""
OpenSearch Indexer with REAL Embeddings
========================================

ใช้ sentence-transformers จริง ๆ ไม่ mock!
"""

import json
import time
from typing import List, Dict, Optional
from opensearchpy import OpenSearch, helpers
import numpy as np
from sentence_transformers import SentenceTransformer


class TourismOpenSearchIndexer:
    """
    OpenSearch indexer with REAL embeddings
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        index_name: str = "thai_tourism_full",
        embedding_model: str = "intfloat/multilingual-e5-base",
        use_ssl: bool = False,
        verify_certs: bool = False,
        timeout: int = 30
    ):
        """
        Initialize with REAL embedding model
        
        Model: intfloat/multilingual-e5-base
        - Support Thai ดี
        - 768 dimensions
        - Speed: ~30-50 docs/sec
        """
        
        self.client = OpenSearch(
            hosts=[{'host': host, 'port': port}],
            http_compress=True,
            use_ssl=use_ssl,
            verify_certs=verify_certs,
            timeout=timeout
        )
        
        self.index_name = index_name
        self.vector_dim = 768
        
        # Load REAL embedding model
        print(f"🔄 Loading embedding model: {embedding_model}")
        print("   (This may take a minute on first run...)")
        
        self.embedding_model = SentenceTransformer(embedding_model)
        
        print(f"✅ Model loaded! Dimension: {self.vector_dim}")
        print(f"✅ Connected to OpenSearch at {host}:{port}")
        print(f"📇 Using index: {self.index_name}")
    
    def create_index(self, delete_if_exists: bool = False):
        """Create OpenSearch index"""
        
        if delete_if_exists and self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
            print(f"🗑️  Deleted existing index: {self.index_name}")
        
        index_body = {
            "settings": {
                "index": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "knn": True,
                    "knn.algo_param.ef_search": 512
                },
                "analysis": {
                    "analyzer": {
                        "thai_analyzer": {
                            "type": "custom",
                            "tokenizer": "thai",
                            "filter": ["lowercase"]
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "content": {
                        "type": "text",
                        "analyzer": "thai_analyzer",
                        "fields": {
                            "keyword": {
                                "type": "keyword",
                                "ignore_above": 256
                            }
                        }
                    },
                    "content_vector": {
                        "type": "knn_vector",
                        "dimension": self.vector_dim,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",  # lucene, not nmslib
                            "parameters": {
                                "ef_construction": 512,
                                "m": 16
                            }
                        }
                    },
                    "metadata": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "keyword"},
                            "district": {"type": "keyword"},
                            "category": {"type": "keyword"},
                            "section_header": {
                                "type": "text",
                                "analyzer": "thai_analyzer",
                                "fields": {"keyword": {"type": "keyword"}}
                            },
                            "parent_section": {"type": "text", "analyzer": "thai_analyzer"},
                            "section_level": {"type": "integer"},
                            "chunk_index": {"type": "integer"},
                            "poi_name": {"type": "text", "analyzer": "thai_analyzer"},
                            "phone": {"type": "keyword"},
                            "website": {"type": "keyword"},
                            "hours": {"type": "text"},
                            "price": {"type": "keyword"},
                            "address": {"type": "text", "analyzer": "thai_analyzer"}
                        }
                    },
                    "token_count": {"type": "integer"},
                    "indexed_at": {
                        "type": "date",
                        "format": "strict_date_optional_time||epoch_millis"
                    }
                }
            }
        }
        
        self.client.indices.create(index=self.index_name, body=index_body)
        print(f"✅ Created index: {self.index_name}")
        print(f"   - Vector dimension: {self.vector_dim}")
        print(f"   - k-NN enabled: Yes")
        print(f"   - Thai analyzer: Yes")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate REAL embedding
        
        ใช้ sentence-transformers จริง ๆ
        """
        embedding = self.embedding_model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return embedding.tolist()
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for batch (faster!)
        
        เหตุผล: Batch processing เร็วกว่าทีละอัน มาก
        """
        print(f"🔄 Generating embeddings for {len(texts)} texts...")
        
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        
        print(f"✅ Embeddings generated!")
        
        return embeddings.tolist()
    
    def prepare_document(self, chunk: Dict, embedding: List[float]) -> Dict:
        """Prepare document for indexing"""
        
        doc = {
            'chunk_id': chunk['chunk_id'],
            'content': chunk['content'],
            'content_vector': embedding,
            'metadata': chunk['metadata'],
            'token_count': chunk['token_count'],
            'indexed_at': time.strftime('%Y-%m-%dT%H:%M:%S')
        }
        
        return doc
    
    def index_chunks_batch(
        self,
        chunks: List[Dict],
        batch_size: int = 32
    ) -> Dict:
        """
        Index chunks with REAL embeddings (batch processing)
        
        เหตุผล:
        - Generate embeddings แบบ batch = เร็วกว่า
        - Bulk index = เร็วกว่า
        """
        
        print(f"\n🔄 Processing {len(chunks)} chunks...")
        
        # Step 1: Generate embeddings (batch)
        texts = [chunk['content'] for chunk in chunks]
        embeddings = self.embed_batch(texts, batch_size=batch_size)
        
        # Step 2: Prepare documents
        print(f"\n📦 Preparing documents...")
        actions = []
        
        for chunk, embedding in zip(chunks, embeddings):
            doc = self.prepare_document(chunk, embedding)
            
            action = {
                '_index': self.index_name,
                '_id': chunk['chunk_id'],
                '_source': doc
            }
            actions.append(action)
        
        print(f"   - Prepared {len(actions)} documents")
        
        # Step 3: Bulk index
        print(f"\n📤 Indexing to OpenSearch...")
        
        success = 0
        failed = 0
        
        try:
            success, errors = helpers.bulk(
                self.client,
                actions,
                chunk_size=batch_size,
                request_timeout=60
            )
            
            if errors:
                failed = len(errors)
                print(f"⚠️  Some documents failed: {errors[:3]}")
            
            print(f"✅ Indexed successfully: {success} documents")
            if failed > 0:
                print(f"❌ Failed: {failed} documents")
            
            # Refresh
            self.client.indices.refresh(index=self.index_name)
            
        except Exception as e:
            print(f"❌ Bulk indexing error: {e}")
            raise
        
        return {
            'success': success,
            'failed': failed,
            'total': len(chunks)
        }
    
    def get_index_stats(self) -> Dict:
        """Get index statistics"""
        
        stats = self.client.indices.stats(index=self.index_name)
        count = self.client.count(index=self.index_name)
        
        index_stats = stats['indices'][self.index_name]
        
        return {
            'document_count': count['count'],
            'size_in_bytes': index_stats['total']['store']['size_in_bytes'],
            'size_mb': round(index_stats['total']['store']['size_in_bytes'] / 1024 / 1024, 2)
        }
    
    def search_sample(self, query: str, size: int = 3) -> List[Dict]:
        """Test search with keyword"""
        
        search_body = {
            "size": size,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["content", "metadata.section_header^2"],
                    "type": "best_fields"
                }
            }
        }
        
        response = self.client.search(index=self.index_name, body=search_body)
        
        results = []
        for hit in response['hits']['hits']:
            results.append({
                'chunk_id': hit['_id'],
                'score': hit['_score'],
                'section': hit['_source']['metadata'].get('section_header', 'N/A'),
                'category': hit['_source']['metadata'].get('category', 'N/A'),
                'preview': hit['_source']['content'][:150] + '...'
            })
        
        return results
    
    def search_semantic(self, query: str, size: int = 5) -> List[Dict]:
        """
        Semantic search using REAL embeddings
        
        เหตุผล: ตอนนี้ใช้ได้แล้ว เพราะมี real embeddings!
        """
        
        print(f"\n🔍 Semantic search: '{query}'")
        
        # Generate query embedding
        query_embedding = self.embed_text(query)
        
        # k-NN search
        search_body = {
            "size": size,
            "query": {
                "knn": {
                    "content_vector": {
                        "vector": query_embedding,
                        "k": size
                    }
                }
            },
            "_source": {
                "excludes": ["content_vector"]
            }
        }
        
        response = self.client.search(index=self.index_name, body=search_body)
        
        results = []
        for hit in response['hits']['hits']:
            results.append({
                'chunk_id': hit['_id'],
                'score': hit['_score'],
                'section': hit['_source']['metadata'].get('section_header', 'N/A'),
                'category': hit['_source']['metadata'].get('category', 'N/A'),
                'content': hit['_source']['content'][:200] + '...'
            })
        
        return results


# Export
__all__ = ['TourismOpenSearchIndexer']