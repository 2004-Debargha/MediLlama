
from typing import TypedDict, List

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

from app.config import MODEL_NAME, SYSTEM_PROMPT
from app.rag.medical_rag import search_medical_documents


# Define the agent's state
class HealthcareState(TypedDict):
    question: str
    context: str
    sources: List[str]
    answer: str


# Connect to your local Qwen model
llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0.2
)


# Node 1: Retrieve medical information
def retrieve_information(state: HealthcareState):

    question = state["question"]

    results = search_medical_documents(question, top_k=3)

    context_parts = []
    sources = []

    for item in results:
        source = f"{item['source']} (page {item['page']})"

        context_parts.append(
            f"Source: {source}\n{item['text']}"
        )

        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    return {
        "context": context,
        "sources": sources
    }


# Node 2: Generate a healthcare answer
def generate_answer(state: HealthcareState):

    question = state["question"]
    context = state["context"]

    if context.strip():
        medical_context = context
    else:
        medical_context = (
            "No relevant medical documents were found. "
            "Do not pretend that a source was retrieved. "
            "If answering with general knowledge, clearly say "
            "that no supporting document was found."
        )

    prompt = f"""
{SYSTEM_PROMPT}

IMPORTANT RULES:
- Do not diagnose the user.
- Do not prescribe medicine or dosage.
- Do not recommend changing treatment.
- Never invent sources or medical facts.
- Distinguish retrieved information from general knowledge.
- If information is insufficient, say so.
- Mention the document and page when using retrieved information.
- For emergency symptoms, advise immediate emergency care.

MEDICAL DOCUMENTS:
{medical_context}

USER QUESTION:
{question}

Write a clear, simple answer.
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# Build LangGraph workflow
workflow = StateGraph(HealthcareState)

workflow.add_node("retrieve", retrieve_information)
workflow.add_node("generate", generate_answer)

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

healthcare_graph = workflow.compile()


# Public function to ask MediLlama
def ask_medillama(question):
    result = healthcare_graph.invoke({
        "question": question,
        "context": "",
        "sources": [],
        "answer": ""
    })

    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }
