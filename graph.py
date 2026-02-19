from langgraph.graph import StateGraph, END
from typing import TypedDict
from rag_pipeline import retrieve
import ollama



class GraphState(TypedDict):
    query: str
    intent: str
    docs: list
    confidence: str
    response: str


def input_processing_node(state: GraphState):

    raw_query = state["query"]

    cleaned_query = raw_query.strip().lower()

    cleaned_query = " ".join(cleaned_query.split())

    state["query"] = cleaned_query

    return state


def intent_node(state: GraphState):
    query = state["query"].lower()

    if "define" in query or "what is" in query:
        state["intent"] = "definition"

    elif "difference" in query or "compare" in query:
        state["intent"] = "comparison"

    elif "how" in query or "explain" in query:
        state["intent"] = "explanation"

    else:
        state["intent"] = "general"

    return state



def retrieval_node(state: GraphState):
    docs = retrieve(state["query"])
    state["docs"] = docs
    return state



def validation_node(state: GraphState):

    if len(state["docs"]) == 0:
        state["confidence"] = "low"
        return state

    best_score = state["docs"][0][1]
    print("Hybrid final score:", best_score)

    if best_score > 0.25:
        state["confidence"] = "high"
    else:
        state["confidence"] = "low"


    return state


def generation_node(state: GraphState):

    context = "\n".join([doc.page_content for doc, _ in state["docs"]])

    prompt = f"""
You are a strict Retrieval-Augmented Generation (RAG) assistant.

Rules:
1. Answer ONLY using the provided context.
2. Do NOT add external knowledge.
3. If answer is not clearly present in context, reply exactly:
   "Information not available in knowledge base."
4. Do NOT guess or expand beyond context.

Context:
{context}

Question:
{state['query']}
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    state["response"] = response["message"]["content"]
    return state


def fallback_node(state: GraphState):
    state["response"] = "⚠️ I cannot find confident information in the knowledge base. Please rephrase your question."
    return state


def formatter_node(state: GraphState):
    state["response"] = f"🤖 Avatar: {state['response']}"
    return state



workflow = StateGraph(GraphState)

workflow.add_node("input_processing", input_processing_node)
workflow.add_node("intent_node", intent_node)
workflow.add_node("retrieve", retrieval_node)
workflow.add_node("validate", validation_node)
workflow.add_node("generate", generation_node)
workflow.add_node("fallback", fallback_node)
workflow.add_node("format", formatter_node)

workflow.set_entry_point("input_processing")

workflow.add_edge("input_processing", "intent_node")
workflow.add_edge("intent_node", "retrieve")
workflow.add_edge("retrieve", "validate")

workflow.add_conditional_edges(
    "validate",
    lambda x: x["confidence"],
    {
        "high": "generate",
        "low": "fallback"
    }
)

workflow.add_edge("generate", "format")
workflow.add_edge("fallback", "format")
workflow.add_edge("format", END)

graph = workflow.compile()
