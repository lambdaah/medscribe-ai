# MedScribe AI

Clinical Documentation Intelligence Platform using Retrieval-Augmented Generation (RAG) architecture.

## Overview
MedScribe AI processes clinical documents, extracts structured information, and enables semantic search over medical records using vector embeddings.

## Features
- **Clinical-Aware Chunking**: Preserves medical section context (MEDICATIONS, ASSESSMENT, etc.)
- **Semantic Search**: Natural language queries using 384-dimensional vector embeddings
- **Production API**: FastAPI with automatic OpenAPI documentation
- **Persistent Storage**: Weaviate vector database with Docker persistence
- **Scalable Architecture**: Containerized microservices ready for horizontal scaling

## Tech Stack
- **Backend**: Python 3.10+, FastAPI, Uvicorn
- **ML/NLP**: Sentence-Transformers, LangChain
- **Vector DB**: Weaviate (self-hosted)
- **Embeddings**: all-MiniLM-L6-v2 (384-dim)
- **Containerization**: Docker, Docker Compose

## Architecture
```
User Query → FastAPI → Vector Search → Weaviate
                ↓           ↓
         Document Upload → Chunking → Embeddings
```

## Quick Start
```bash
# Start Weaviate
docker-compose up -d

# Install dependencies
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start API
uvicorn api.main:app --reload
```

## API Endpoints
- `POST /documents/upload` - Upload clinical documents
- `POST /query` - Semantic search over documents
- `GET /documents/{id}/stats` - Document statistics
- `DELETE /documents/{id}` - Delete document

## Example Usage
```bash
# Upload document
curl -X POST "http://localhost:8000/documents/upload" \
  -F "file=@discharge_summary.txt"

# Query document
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "abc-123", "query": "What medications?", "top_k": 3}'
```

## Key Design Decisions
1. **Weaviate over Pinecone**: Self-hosted to avoid vendor lock-in and monthly costs
2. **Local embeddings**: Sentence-transformers runs locally (no API costs)
3. **Clinical chunking**: Preserves section headers for better context
4. **FastAPI**: Async support, auto-docs, production-ready

## Future Enhancements
- [ ] LLM integration for structured extraction (GPT-4/Claude)
- [ ] Fine-tuned model for clinical NER (Phi-3 Mini on i2b2 dataset)
- [ ] PostgreSQL for user management and metadata
- [ ] React frontend with document viewer
- [ ] Batch processing with Celery
- [ ] Model versioning with MLflow

## Performance
- Upload: ~500ms for 5KB document
- Query latency: <200ms (p95)
- Embedding generation: ~50ms per chunk
- Database: Supports millions of chunks

## License
MIT