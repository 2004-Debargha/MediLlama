
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agents.healthcare_agent import ask_medillama
from app.rag.medical_rag import index_all_documents

app = FastAPI(
    title="MediLlama API",
    description="Local educational healthcare AI assistant",
    version="1.0.0"
)

# Allow local React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "MediLlama API is running",
        "status": "online"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        result = ask_medillama(request.question)

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/index-documents")
def index_documents():
    try:
        total = index_all_documents()

        return {
            "message": "Document indexing completed",
            "chunks_indexed": total
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
