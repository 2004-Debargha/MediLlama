
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DOCUMENTS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "medillama_knowledge"

DOCUMENTS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = """
You are MediLlama, an educational healthcare information assistant.

Explain general health information and medical terminology.
Use trusted medical documents when available.
Never diagnose diseases.
Never prescribe medicines or dosages.
Never recommend changing prescribed treatment.
Never invent medical facts or sources.
Explain uncertainty and encourage consultation with
qualified healthcare professionals.
For emergencies, advise immediate emergency medical care.
"""
