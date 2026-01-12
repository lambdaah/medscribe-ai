# backend/api/main.py

from dotenv import load_dotenv
import os

# Load environment variables from .env file FIRST
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os
import uuid
from typing import List, Optional
from services.rag_service import ClinicalRAGService  # Add this if missing

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.document_processor import ClinicalDocumentProcessor
from services.vector_store import ClinicalVectorStore

# Initialize FastAPI app
app = FastAPI(
    title="MedScribe AI API",
    description="Clinical Documentation Intelligence Platform",
    version="1.0.0"
)

# Add CORS middleware (for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
# Initialize RAG service (add after vector_store initialization)

processor = ClinicalDocumentProcessor()
vector_store = ClinicalVectorStore()

try:
    rag_service = ClinicalRAGService(vector_store)
    print("✓ RAG service initialized with LLM")
except Exception as e:
    print(f"⚠ RAG service failed to initialize: {e}")
    print("  Make sure OPENAI_API_KEY is set in .env")
    rag_service = None


# Request/Response Models
class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_created: int
    status: str

class QueryRequest(BaseModel):
    doc_id: str
    query: str
    top_k: int = 5

class QueryResult(BaseModel):
    id: str
    content: str
    section: str
    similarity: float

class QueryResponse(BaseModel):
    query: str
    results: List[QueryResult]
    total_results: int

class HealthCheck(BaseModel):
    status: str
    version: str
    services: dict

class RAGExtractionRequest(BaseModel):
    doc_id: str
    query: str
    top_k: int = 5

class Finding(BaseModel):
    type: str
    value: str
    section: str
    confidence: str
    details: Optional[str] = None

class RAGExtractionResponse(BaseModel):
    query: str
    summary: str
    findings: List[Finding]
    sections_searched: List[str]
    retrieved_chunks: int

# Routes
@app.get("/", response_model=HealthCheck)
async def root():
    """Health check endpoint"""
    try:
        stats = vector_store.get_stats()
        weaviate_status = "healthy"
    except:
        weaviate_status = "unhealthy"
    
    return {
        "status": "healthy",
        "version": "1.0.0",
        "services": {
            "api": "healthy",
            "weaviate": weaviate_status,
            "vector_store_chunks": stats.get("total_chunks", 0) if weaviate_status == "healthy" else 0
        }
    }

@app.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    try:
        print(f"[DEBUG] Received file: {file.filename}")
        
        # Read file content
        content = await file.read()
        print(f"[DEBUG] File size: {len(content)} bytes")
        
        # Decode text
        try:
            text = content.decode('utf-8')
            print(f"[DEBUG] Decoded text length: {len(text)} chars")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text")
        
        # Generate document ID
        doc_id = str(uuid.uuid4())
        print(f"[DEBUG] Generated doc_id: {doc_id}")
        
        # Process document
        chunks = processor.process_document(
            text=text,
            doc_id=doc_id,
            metadata={"filename": file.filename}
        )
        print(f"[DEBUG] Created {len(chunks)} chunks")
        
        # Print first chunk's doc_id to verify
        if chunks:
            print(f"[DEBUG] First chunk doc_id: {chunks[0].metadata.get('doc_id')}")
        
        # Index in vector store
        vector_store.index_documents(chunks)
        print(f"[DEBUG] Indexed chunks")
        
        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks_created": len(chunks),
            "status": "indexed"
        }
        
    except Exception as e:
        print(f"[ERROR] Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")
    
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query documents using semantic search
    
    Retrieves relevant chunks from specified document
    """
    try:
        # Search vector store
        results = vector_store.similarity_search(
            query=request.query,
            doc_id=request.doc_id,
            k=request.top_k
        )
        
        # Format results
        formatted_results = [
            QueryResult(
                id=r["id"],
                content=r["content"],
                section=r["section"],
                similarity=r["similarity"]
            )
            for r in results
        ]
        
        return {
            "query": request.query,
            "results": formatted_results,
            "total_results": len(formatted_results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying documents: {str(e)}")

@app.get("/documents/{doc_id}/stats")
async def get_document_stats(doc_id: str):
    """Get statistics for a specific document"""
    try:
        results = vector_store.similarity_search(
            query="document",
            doc_id=doc_id,
            k=1000  # Get all chunks
        )
        
        if not results:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Count sections
        sections = {}
        for r in results:
            section = r["section"]
            sections[section] = sections.get(section, 0) + 1
        
        return {
            "doc_id": doc_id,
            "total_chunks": len(results),
            "sections": sections
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving stats: {str(e)}")

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and all its chunks"""
    try:
        deleted_count = vector_store.delete_document(doc_id)
        
        if deleted_count == 0:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return {
            "doc_id": doc_id,
            "chunks_deleted": deleted_count,
            "status": "deleted"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")

@app.post("/rag/extract", response_model=RAGExtractionResponse)
async def rag_extract_information(request: RAGExtractionRequest):
    """
    Extract structured clinical information using full RAG pipeline.
    
    Combines vector retrieval with LLM generation for structured extraction.
    """
    if not rag_service:
        raise HTTPException(
            status_code=503,
            detail="RAG service unavailable. Set OPENAI_API_KEY in .env file"
        )
    
    try:
        result = rag_service.extract_information(
            query=request.query,
            doc_id=request.doc_id,
            top_k=request.top_k
        )
        
        if "error" in result:
            raise HTTPException(
                status_code=500,
                detail=f"RAG extraction failed: {result['error']}"
            )
        
        formatted_findings = []
        for finding in result.get("findings", []):
            formatted_findings.append(Finding(
                type=finding.get("type", "unknown"),
                value=finding.get("value", ""),
                section=finding.get("section", "unknown"),
                confidence=finding.get("confidence", "medium"),
                details=finding.get("details")
            ))
        
        return RAGExtractionResponse(
            query=request.query,
            summary=result.get("summary", ""),
            findings=formatted_findings,
            sections_searched=result.get("sections_searched", []),
            retrieved_chunks=result.get("retrieved_chunks", 0)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {str(e)}"
        )

@app.get("/rag/status")
async def rag_status():
    """Check if RAG service (LLM) is available"""
    return {
        "rag_available": rag_service is not None,
        "llm_model": "gpt-4o-mini" if rag_service else None,
        "requires": "OPENAI_API_KEY environment variable"
    }


# Run with: uvicorn api.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)