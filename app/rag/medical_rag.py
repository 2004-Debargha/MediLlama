
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
)

# Load embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# Create persistent ChromaDB database
client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


def read_document(file_path):
    """Read PDF, TXT, or Markdown files."""

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(path))
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                pages.append({
                    "text": text,
                    "page": page_number
                })

        return pages

    elif extension in [".txt", ".md"]:
        text = path.read_text(encoding="utf-8", errors="ignore")

        return [{
            "text": text,
            "page": 1
        }]

    else:
        raise ValueError("Only PDF, TXT, and MD files are supported.")


def split_text(text, chunk_size=450, overlap=70):
    """Split text into overlapping word chunks."""

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def index_document(file_path):
    """Extract, split, embed, and store a document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    pages = read_document(path)

    ids = []
    documents = []
    metadatas = []

    for page in pages:
        chunks = split_text(page["text"])

        for chunk_number, chunk in enumerate(chunks):
            ids.append(
                f"{path.stem}_page{page['page']}_chunk{chunk_number}"
            )

            documents.append(chunk)

            metadatas.append({
                "source": path.name,
                "page": page["page"],
                "chunk": chunk_number
            })

    if not documents:
        return 0

    embeddings = embedding_model.encode(
        documents,
        normalize_embeddings=True
    ).tolist()

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(documents)


def search_medical_documents(question, top_k=3):
    """Retrieve relevant medical information."""

    if collection.count() == 0:
        return []

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count())
    )

    retrieved = []

    if results["documents"]:
        for i, document in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i]

            retrieved.append({
                "text": document,
                "source": metadata["source"],
                "page": metadata["page"]
            })

    return retrieved


def index_all_documents():
    """Index all supported files inside the documents folder."""

    total = 0

    for path in DOCUMENTS_DIR.iterdir():
        if path.suffix.lower() in [".pdf", ".txt", ".md"]:
            try:
                count = index_document(path)
                print(f"Indexed {path.name}: {count} chunks")
                total += count
            except Exception as error:
                print(f"Error indexing {path.name}: {error}")

    return total
