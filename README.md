# Intelligent Document Q&A Platform

Production RAG system using LlamaIndex + Pinecone + FastAPI on GCP Cloud Run.

## Live API
https://document-qa-api-746368083201.asia-south1.run.app/docs

## Stack
- LlamaIndex + Pinecone (vector storage, semantic search)
- Vertex AI text-embedding-004 (custom VertexEmbedding wrapper)
- Gemini 2.5 Flash (answer generation)
- FastAPI (async endpoints, Pydantic models, Swagger /docs)
- Docker + GCP Cloud Run (scale-to-zero, HTTPS)

## Endpoints
- POST /upload — upload PDF/TXT documents, index to Pinecone
- POST /query — ask questions, get answers with source citations
- GET /health — liveness check

## Key Technical Decisions
- Custom VertexEmbedding wrapper bridges LlamaIndex and Vertex AI ADC
- ThreadPoolExecutor resolves asyncio conflict between FastAPI and LiteLLM
- Pinecone vectors persist across restarts — VectorStoreIndex.from_vector_store() on startup
