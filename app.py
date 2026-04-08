from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, StorageContext
from llama_index.core.embeddings import BaseEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.pinecone import PineconeVectorStore
from vertexai.language_models import TextEmbeddingModel
from google.cloud import aiplatform
from pinecone import Pinecone, ServerlessSpec
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv
import os, shutil, asyncio
from concurrent.futures import ThreadPoolExecutor

load_dotenv()

PROJECT_ID = "vehicle-diagnostics-491610"
REGION     = "asia-south1"
aiplatform.init(project=PROJECT_ID, location=REGION)

Settings.llm = GoogleGenAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY")
)

class VertexEmbedding(BaseEmbedding):
    def __init__(self):
        super().__init__()
        self._model = TextEmbeddingModel.from_pretrained("text-embedding-004")

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._model.get_embeddings([text])[0].values

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._model.get_embeddings([query])[0].values

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [e.values for e in self._model.get_embeddings(texts)]

Settings.embed_model = VertexEmbedding()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
if "company-docs" not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name="company-docs",
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

vector_store = PineconeVectorStore(pinecone_index=pc.Index("company-docs"))
storage_ctx  = StorageContext.from_defaults(vector_store=vector_store)
index        = None

app = FastAPI(title="Document Q&A API", version="1.0")
executor = ThreadPoolExecutor(max_workers=4)


class QueryRequest(BaseModel):
    question: str
    top_k:    int = 3

class QueryResponse(BaseModel):
    answer:  str
    sources: List[str]


def _run_query(question: str, top_k: int):
    """Run LlamaIndex query in a thread — avoids asyncio conflict."""
    engine = index.as_query_engine(similarity_top_k=top_k)
    resp   = engine.query(question)
    sources = [n.metadata.get("file_name", "") for n in resp.source_nodes]
    return str(resp), sources


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    global index
    os.makedirs("./docs", exist_ok=True)
    for f in files:
        with open(f"./docs/{f.filename}", "wb") as out:
            shutil.copyfileobj(f.file, out)
    docs  = SimpleDirectoryReader("./docs").load_data()
    index = VectorStoreIndex.from_documents(docs, storage_context=storage_ctx)
    return {"status": "indexed", "documents": len(docs)}


@app.post("/query", response_model=QueryResponse)
async def query_docs(req: QueryRequest):
    if index is None:
        return QueryResponse(
            answer="No documents uploaded yet. Use /upload first.",
            sources=[]
        )
    # Run in thread pool — prevents asyncio.run() conflict with FastAPI event loop
    loop   = asyncio.get_event_loop()
    answer, sources = await loop.run_in_executor(
        executor, _run_query, req.question, req.top_k
    )
    return QueryResponse(answer=answer, sources=sources)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Document Q&A API"}
