# backend/services/vector_store.py

from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import weaviate
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Document:
    """Simple document class"""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}


class ClinicalVectorStore:
    """
    Manages vector embeddings and similarity search for clinical documents.
    Uses Weaviate for vector storage and sentence-transformers for embeddings.
    """
    
    def __init__(
        self,
        weaviate_url: str = "http://localhost:8080",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        class_name: str = "ClinicalDocument"
    ):
        """
        Initialize vector store.
        
        Args:
            weaviate_url: Weaviate instance URL
            embedding_model: Hugging Face model for embeddings
            class_name: Weaviate class name for documents
        """
        self.class_name = class_name
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dim}")
        
        # Initialize Weaviate client
        logger.info(f"Connecting to Weaviate at {weaviate_url}")
        self.client = weaviate.Client(
            url=weaviate_url,
            timeout_config=(5, 15)  # (connection, read) timeout
        )
        
        # Create schema if it doesn't exist
        self._initialize_schema()
    
    def _initialize_schema(self):
        """
        Create Weaviate schema for clinical documents.
        """
        # Check if class already exists
        try:
            self.client.schema.get(self.class_name)
            logger.info(f"Class {self.class_name} already exists")
            return
        except:
            pass
        
        # Define schema
        schema = {
            "class": self.class_name,
            "description": "Clinical document chunks with embeddings",
            "vectorizer": "none",  # We provide our own vectors
            "properties": [
                {
                    "name": "content",
                    "dataType": ["text"],
                    "description": "Chunk text content"
                },
                {
                    "name": "doc_id",
                    "dataType": ["string"],
                    "description": "Parent document ID"
                },
                {
                    "name": "section",
                    "dataType": ["string"],
                    "description": "Clinical section name"
                },
                {
                    "name": "chunk_index",
                    "dataType": ["int"],
                    "description": "Chunk index within document"
                },
                {
                    "name": "metadata",
                    "dataType": ["text"],
                    "description": "Additional metadata as JSON string"
                }
            ]
        }
        
        # Create class
        self.client.schema.create_class(schema)
        logger.info(f"Created Weaviate class: {self.class_name}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for text.
        """
        embedding = self.embedding_model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()
    
    def index_documents(self, chunks: List) -> List[str]:
        """
        Index document chunks in vector store.
        
        Args:
            chunks: List of Document objects with page_content and metadata
            
        Returns:
            List of created document IDs
        """
        if not chunks:
            return []
        
        logger.info(f"Indexing {len(chunks)} chunks...")
        
        # Batch insert for efficiency
        self.client.batch.configure(batch_size=100)
        
        created_ids = []
        
        with self.client.batch as batch:
            for chunk in chunks:
                # Generate embedding
                vector = self.generate_embedding(chunk.page_content)
                
                # Prepare data object
                data_object = {
                    "content": chunk.page_content,
                    "doc_id": chunk.metadata.get("doc_id", "unknown"),
                    "section": chunk.metadata.get("section", "unknown"),
                    "chunk_index": chunk.metadata.get("chunk_index", 0),
                    "metadata": str(chunk.metadata)  # Store full metadata as string
                }
                
                # Add to batch
                obj_id = batch.add_data_object(
                    data_object=data_object,
                    class_name=self.class_name,
                    vector=vector
                )
                created_ids.append(obj_id)
        
        logger.info(f"Successfully indexed {len(created_ids)} chunks")
        return created_ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        doc_id: Optional[str] = None,
        section: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for similar chunks using semantic similarity.
        
        Args:
            query: Search query text
            k: Number of results to return
            doc_id: Optional filter by document ID
            section: Optional filter by section
            
        Returns:
            List of results with content, metadata, and similarity scores
        """
        # Generate query embedding
        query_vector = self.generate_embedding(query)
        
        # Build where filter
        where_filter = None
        if doc_id or section:
            conditions = []
            if doc_id:
                conditions.append({
                    "path": ["doc_id"],
                    "operator": "Equal",
                    "valueString": doc_id
                })
            if section:
                conditions.append({
                    "path": ["section"],
                    "operator": "Equal",
                    "valueString": section
                })
            
            if len(conditions) == 1:
                where_filter = conditions[0]
            else:
                where_filter = {
                    "operator": "And",
                    "operands": conditions
                }
        
        # Execute search
        query_builder = (
            self.client.query
            .get(self.class_name, ["content", "doc_id", "section", "chunk_index", "metadata"])
            .with_near_vector({"vector": query_vector})
            .with_limit(k)
            .with_additional(["distance", "id"])
        )
        
        if where_filter:
            query_builder = query_builder.with_where(where_filter)
        
        result = query_builder.do()
        
        # Parse results
        if "data" not in result or "Get" not in result["data"]:
            return []
        
        chunks = result["data"]["Get"][self.class_name]
        
        # Format results
        formatted_results = []
        for chunk in chunks:
            formatted_results.append({
                "id": chunk["_additional"]["id"],
                "content": chunk["content"],
                "doc_id": chunk["doc_id"],
                "section": chunk["section"],
                "chunk_index": chunk["chunk_index"],
                "similarity": 1 - chunk["_additional"]["distance"],  # Convert distance to similarity
            })
        
        logger.info(f"Found {len(formatted_results)} results for query: '{query[:50]}...'")
        return formatted_results
    
    def delete_document(self, doc_id: str) -> int:
        """
        Delete all chunks for a document.
        
        Returns:
            Number of chunks deleted
        """
        where_filter = {
            "path": ["doc_id"],
            "operator": "Equal",
            "valueString": doc_id
        }
        
        result = self.client.batch.delete_objects(
            class_name=self.class_name,
            where=where_filter
        )
        
        deleted_count = result.get("results", {}).get("successful", 0)
        logger.info(f"Deleted {deleted_count} chunks for document {doc_id}")
        return deleted_count
    
    def get_stats(self) -> Dict:
        """
        Get statistics about indexed documents.
        """
        result = self.client.query.aggregate(self.class_name).with_meta_count().do()
        
        count = 0
        if "data" in result and "Aggregate" in result["data"]:
            count = result["data"]["Aggregate"][self.class_name][0]["meta"]["count"]
        
        return {
            "total_chunks": count,
            "embedding_dimension": self.embedding_dim,
            "class_name": self.class_name
        }


# Example usage
if __name__ == "__main__":
    # Initialize vector store
    vector_store = ClinicalVectorStore()
    
    # Create sample documents
    sample_chunks = [
        Document(
            page_content="Patient prescribed Lisinopril 10mg daily for hypertension.",
            metadata={"doc_id": "test-001", "section": "MEDICATIONS", "chunk_index": 0}
        ),
        Document(
            page_content="Chest X-ray shows no acute infiltrates. Heart size normal.",
            metadata={"doc_id": "test-001", "section": "IMAGING", "chunk_index": 1}
        ),
    ]
    
    # Index documents
    ids = vector_store.index_documents(sample_chunks)
    print(f"Indexed {len(ids)} chunks")
    
    # Search
    results = vector_store.similarity_search("What medications was the patient on?", k=2)
    
    print("\nSearch Results:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Similarity: {result['similarity']:.3f}")
        print(f"   Section: {result['section']}")
        print(f"   Content: {result['content']}")
    
    # Get stats
    stats = vector_store.get_stats()
    print(f"\nVector Store Stats: {stats}")