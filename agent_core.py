"""
Personal AI Agent with Ollama, persistent memory, tool calling, and PDF/TXT RAG.

Requirements:
    pip install -U ollama chromadb sentence-transformers pypdf requests

Before running:
    1. Start Ollama.
    2. Make sure the model is installed:
           ollama pull qwen2.5:3b
    3. Run:
           python agent.py

This file creates memory.json, documents/, and chroma_db/ beside agent.py.
"""

import ast
import json
import operator
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


# -------------------- CONFIGURATION --------------------

BASE_DIR = Path(__file__).resolve().parent
MEMORY_FILE = BASE_DIR / "memory.json"
DOCUMENTS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"

MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "personal_agent_knowledge"

DOCUMENTS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)


# -------------------- MEMORY --------------------

DEFAULT_MEMORY = {
    "user_name": [],
    "skills": [],
    "preferences": [],
    "facts": []
}


def flatten_strings(data: Any) -> list[str]:
    """Safely flatten strings from nested lists/dictionaries."""
    result = []

    if isinstance(data, str):
        value = data.strip()
        if value:
            result.append(value)
    elif isinstance(data, list):
        for item in data:
            result.extend(flatten_strings(item))
    elif isinstance(data, dict):
        for item in data.values():
            result.extend(flatten_strings(item))

    return result


def load_memory() -> dict:
    """Load memory and repair old/nested memory formats."""
    if not MEMORY_FILE.exists():
        return {key: list(value) for key, value in DEFAULT_MEMORY.items()}

    try:
        with MEMORY_FILE.open("r", encoding="utf-8") as file:
            raw = json.load(file)

        if not isinstance(raw, dict):
            raw = {}

        repaired = {}
        for key in DEFAULT_MEMORY:
            repaired[key] = flatten_strings(raw.get(key, []))

        # Preserve any additional categories safely.
        for key, value in raw.items():
            if key not in repaired:
                repaired[str(key)] = flatten_strings(value)

        return repaired
    except (json.JSONDecodeError, OSError, TypeError) as error:
        print(f"[Memory warning] Could not read memory.json: {error}")
        return {key: list(value) for key, value in DEFAULT_MEMORY.items()}


memory = load_memory()


def save_memory() -> None:
    """Write memory atomically so a partial write does not corrupt the file."""
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_path = MEMORY_FILE.with_suffix(".json.tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(memory, file, indent=4, ensure_ascii=False)

    os.replace(temp_path, MEMORY_FILE)


def update_memory(key: str, value: Any) -> str:
    """Add one or more values to memory, handling nested lists safely."""
    global memory

    if not isinstance(memory, dict):
        memory = {}

    if key not in memory or not isinstance(memory[key], list):
        memory[key] = flatten_strings(memory.get(key, []))

    existing = flatten_strings(memory[key])
    new_values = flatten_strings(value)
    seen = {item.casefold() for item in existing}

    added = []
    for item in new_values:
        item = item.strip()
        if item and item.casefold() not in seen:
            existing.append(item)
            added.append(item)
            seen.add(item.casefold())

    memory[key] = existing
    save_memory()

    if added:
        return f"Saved under {key}: {', '.join(added)}"
    return f"That information is already saved under {key}."


def memory_summary() -> str:
    if not memory:
        return "No saved memories."

    lines = []
    for key, values in memory.items():
        safe_values = flatten_strings(values)
        if safe_values:
            lines.append(f"{key}: {', '.join(safe_values)}")

    return "\n".join(lines) if lines else "No saved memories yet."


def handle_memory_request(user_text: str) -> str | None:
    """Handle straightforward remember/recall requests before asking the LLM."""
    text = user_text.strip()
    lower = text.casefold()

    if any(phrase in lower for phrase in (
        "what do you remember", "what do you know about me",
        "show my memory", "show saved memory", "which skills do you remember",
        "what skills do you remember", "list my skills"
    )):
        return memory_summary()

    patterns = [
        (r"(?:my name is|remember my name is|call me)\s+(.+)", "user_name"),
        (r"(?:i know|i can use|my skills are|save my skills as)\s+(.+)", "skills"),
        (r"(?:remember that|save that|remember|save this fact)\s+(.+)", "facts"),
        (r"(?:my preference is|i prefer|remember my preference)\s+(.+)", "preferences"),
    ]

    for pattern, category in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip().rstrip(".!?")
            if value:
                # Split simple skill lists on commas and "and".
                if category == "skills":
                    parts = re.split(r",|\band\b", value, flags=re.IGNORECASE)
                    return update_memory(category, [part.strip() for part in parts if part.strip()])
                return update_memory(category, value)

    return None


# -------------------- RAG / DOCUMENT SEARCH --------------------

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError("Supported files are PDF, TXT, and MD.")


def split_into_chunks(text: str, chunk_words: int = 450, overlap: int = 70) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap

    return chunks


def ingest_document(file_path: str) -> str:
    path = Path(file_path).expanduser()
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()

    if not path.exists() or not path.is_file():
        return f"File not found: {path}"

    try:
        content = read_document(path)
        chunks = split_into_chunks(content)

        if not chunks:
            return "The document contains no extractable text."

        # Stable IDs prevent collisions and allow re-ingestion to update.
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", path.stem)[:40]
        ids = [f"{safe_name}_{i}" for i in range(len(chunks))]
        embeddings = embedding_model.encode(chunks, normalize_embeddings=True).tolist()
        metadatas = [{"source": path.name, "chunk": i} for i in range(len(chunks))]

        # Remove old chunks for this source before adding refreshed chunks.
        collection.delete(where={"source": path.name})
        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return f"Successfully indexed {path.name}: {len(chunks)} text chunks."
    except Exception as error:
        return f"Could not index document: {error}"


def search_knowledge(query: str, top_k: int = 4) -> str:
    if collection.count() == 0:
        return "No documents have been indexed yet. Put a PDF/TXT/MD file in the documents folder and use the index command."

    try:
        query_embedding = embedding_model.encode(
            [query], normalize_embeddings=True
        ).tolist()

        result = collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]

        if not docs:
            return "No relevant document passages found."

        output = []
        for index, doc in enumerate(docs):
            source = metas[index].get("source", "unknown") if index < len(metas) else "unknown"
            output.append(f"[Source: {source}]\n{doc}")

        return "\n\n---\n\n".join(output)
    except Exception as error:
        return f"Document search failed: {error}"


def index_documents_folder() -> None:
    supported = {".pdf", ".txt", ".md"}
    files = [p for p in DOCUMENTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in supported]

    for path in files:
        # Skip documents already represented in the collection.
        try:
            existing = collection.get(where={"source": path.name}, include=["metadatas"])
            if existing.get("ids"):
                continue
        except Exception:
            pass
        print(ingest_document(str(path)))


# -------------------- TOOLS --------------------

def safe_calculator(expression: str) -> str:
    """Evaluate basic arithmetic without eval()."""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent is too large.")
            return allowed_operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](evaluate(node.operand))
        raise ValueError("Only basic arithmetic is allowed.")

    try:
        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)
        return str(result)
    except Exception as error:
        return f"Calculator error: {error}"


def get_current_datetime() -> str:
    return datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M:%S %p %Z")



def get_weather(city: str) -> str:
    try:
        city = city.strip()

        # Handle common Indian city names explicitly
        city_aliases = {
            "kolkata": "Kolkata, West Bengal, India",
            "calcutta": "Kolkata, West Bengal, India",
            "delhi": "New Delhi, Delhi, India",
            "mumbai": "Mumbai, Maharashtra, India",
            "bangalore": "Bengaluru, Karnataka, India"
        }

        search_city = city_aliases.get(city.casefold(), city)

        geo_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": search_city,
                "count": 5,
                "language": "en",
                "format": "json"
            },
            timeout=20
        )
        geo_response.raise_for_status()

        places = geo_response.json().get("results", [])

        if not places:
            return f"City not found: {city}. Try Kolkata, West Bengal, India."

        # Prefer a result in India when available
        place = next(
            (p for p in places if p.get("country") == "India"),
            places[0]
        )

        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "apparent_temperature,"
                    "wind_speed_10m"
                ),
                "timezone": "auto"
            },
            timeout=20
        )
        weather_response.raise_for_status()

        current = weather_response.json().get("current", {})

        return (
            f"Current weather in {place['name']}, "
            f"{place.get('admin1', '')}, India:\n"
            f"Temperature: {current.get('temperature_2m')}°C\n"
            f"Feels like: {current.get('apparent_temperature')}°C\n"
            f"Humidity: {current.get('relative_humidity_2m')}%\n"
            f"Wind speed: {current.get('wind_speed_10m')} km/h"
        )

    except requests.RequestException as error:
        return f"Weather API connection error: {error}"
    except Exception as error:
        return f"Weather error: {error}"


def dispatch_tool(name: str, args: dict) -> str:
    try:
        if name == "calculator":
            return safe_calculator(str(args.get("expression", "")))
        if name == "get_datetime":
            return get_current_datetime()
        if name == "get_weather":
            return get_weather(str(args.get("city", "")))
        if name == "remember_information":
            return update_memory(
                str(args.get("category", "facts")),
                args.get("information", "")
            )
        if name == "recall_memory":
            return memory_summary()
        if name == "search_documents":
            return search_knowledge(str(args.get("query", "")))
        if name == "index_document":
            return ingest_document(str(args.get("file_path", "")))
        return f"Unknown tool: {name}"
    except Exception as error:
        return f"Tool {name} failed: {error}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remember_information",
            "description": "Save information about the user in persistent memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["user_name", "skills", "preferences", "facts"]
                    },
                    "information": {"type": "string"}
                },
                "required": ["category", "information"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Show all saved information about the user.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search indexed PDF/TXT/MD documents and return relevant passages.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "index_document",
            "description": "Index a PDF, TXT, or MD file into the RAG knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"]
            }
        }
    }
]


# -------------------- CHAT LOOP --------------------

SYSTEM_PROMPT = """
You are a helpful personal AI assistant.
You can use tools for calculations, date/time, weather, persistent memory,
and document retrieval (RAG).

Rules:
- Use tools when the user asks for something a tool can do.
- If the user asks what you remember, use recall_memory.
- If the user asks about an indexed document, use search_documents.
- Never claim that information was saved unless the memory tool confirms it.
- When answering from document passages, identify the source file.
- If you do not know something, say so clearly.
- Keep answers clear and practical.
"""


def chat_with_agent(user_text: str, history: list[dict]) -> str:
    history.append({"role": "user", "content": user_text})

    # Include memory as context, without treating it as a new user instruction.
    context = memory_summary()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\nSaved user memory:\n" + context}
    ] + history[-16:]

    try:
        for _ in range(5):
            response = ollama.chat(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                options={"temperature": 0.2}
            )

            assistant_message = response.message
            messages.append(assistant_message)

            tool_calls = getattr(assistant_message, "tool_calls", None)
            if not tool_calls:
                answer = assistant_message.content or "I couldn't generate a response."
                history.append({"role": "assistant", "content": answer})
                return answer

            for tool_call in tool_calls:
                function = tool_call.function
                tool_name = function.name
                tool_args = function.arguments or {}
                if not isinstance(tool_args, dict):
                    tool_args = {}
                tool_result = dispatch_tool(tool_name, tool_args)

                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": str(tool_result)
                })

        answer = "I reached the tool-call limit for this turn. Please try a shorter request."
        history.append({"role": "assistant", "content": answer})
        return answer

    except Exception as error:
        error_text = str(error)
        return (
            "I couldn't contact Ollama or complete the request.\n"
            f"Details: {error_text}\n\n"
            "Check that Ollama is running and that the model is installed:\n"
            f"    ollama pull {MODEL}"
        )


def main() -> None:
    print("\n======================================")
    print("       PERSONAL OLLAMA AI AGENT")
    print("======================================")
    print(f"Model: {MODEL}")
    print("Commands: /help, /memory, /index, /quit")
    print(f"Add PDF/TXT/MD files to: {DOCUMENTS_DIR}")
    print("Loading existing documents (if any)...")
    index_documents_folder()
    print("\nAgent is ready. Type your message.\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        command = user_input.casefold()

        if command in ("/quit", "exit", "quit"):
            print("Goodbye!")
            break

        if command == "/help":
            print(
                "\nExamples:\n"
                "- Calculate 250 * 45\n"
                "- Remember my name is Debargha\n"
                "- I know Java and Python\n"
                "- What skills do you remember about me?\n"
                "- What is the weather in Kolkata?\n"
                "- Explain Java arrays from my PDF\n"
                "- /index documents/java.pdf\n"
                "- /memory\n"
                "- /quit\n"
            )
            continue

        if command == "/memory":
            print("\nAgent:", memory_summary(), "\n")
            continue

        if command.startswith("/index "):
            file_path = user_input[7:].strip().strip('"')
            print("\nAgent:", ingest_document(file_path), "\n")
            continue

        # Deterministic memory handling prevents the LLM from mis-parsing
        # simple remember/recall commands.
        memory_result = handle_memory_request(user_input)
        if memory_result is not None:
            print("\nAgent:", memory_result, "\n")
            continue

        answer = chat_with_agent(user_input, history)
        print("\nAgent:", answer, "\n")


if __name__ == "__main__":
    main()
