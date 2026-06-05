"""LangGraph Orchestrator — fast agentic RAG pipeline for medical QA.

Optimized for Groq free tier (6,000 TPM):
- Agent 1: Query Analyzer (rule-based, NO LLM call)
- Agent 2: Retriever (ChromaDB + BM25, NO LLM call)
- Agent 3: Synthesizer (1 LLM call — the only one that matters)
- Agent 4: Hallucination Guard (lightweight LLM call)

Total: 2 LLM calls max with 1-sec delay = ~5 sec response time
"""

import json
import logging
import re
import time
from typing import Any, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from app.config import get_settings
from chains.search import hybrid_search

logger = logging.getLogger(__name__)

# ─── Limits for Groq free tier ───────────────────────────────────────
MAX_CONTEXT_CHARS = 3000
MAX_GUARD_CONTEXT_CHARS = 1200
MAX_GUARD_ANSWER_CHARS = 800
RATE_LIMIT_DELAY_SEC = 1  # 1 second between LLM calls (was 3)


# ─── Conversation Memory ────────────────────────────────────────────
_memory: dict[str, list[str]] = {}

def _get_history(sid: str) -> list[str]:
    return _memory.get(sid, [])

def _save_history(sid: str, q: str, a: str):
    if sid not in _memory:
        _memory[sid] = []
    _memory[sid].append(f"User: {q}")
    _memory[sid].append(f"Assistant: {a}")
    _memory[sid] = _memory[sid][-8:]


# ─── LLM ─────────────────────────────────────────────────────────────

def get_llm():
    s = get_settings()
    if s.llm_provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=s.groq_api_key, model_name=s.model_name,
                        temperature=s.temperature, max_tokens=s.max_tokens)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(api_key=s.openai_api_key, model=s.model_name,
                          temperature=s.temperature, max_tokens=s.max_tokens)


# ─── Pipeline State ─────────────────────────────────────────────────

class RAGState(TypedDict):
    query: str
    session_id: str
    chat_history: list[str]
    intent: str
    strategy: str
    sub_queries: list[str]
    refined_query: str
    context: str
    sources: list[dict]
    answer: str
    is_grounded: bool
    start_time: float
    time_ms: float


# ═══════════════════════════════════════════════════════════════════
#  Node 1: Query Analyzer — RULE-BASED (no LLM call = instant)
# ═══════════════════════════════════════════════════════════════════

GREETINGS = {"hello", "hi", "hey", "thanks", "thank you", "bye", "good morning",
             "good evening", "how are you", "what can you do"}

COMPARE_WORDS = {"compare", "vs", "versus", "difference", "between", "differ"}

def analyze_node(state: RAGState) -> RAGState:
    """Rule-based query analysis — no LLM call needed, instant."""
    query = state["query"].strip()
    query_lower = query.lower()
    logger.info(f"[Analyze] Query: {query[:60]}...")

    # Check conversational
    if query_lower in GREETINGS or len(query_lower) < 5:
        return {**state, "intent": "conversational", "strategy": "direct",
                "refined_query": query, "sub_queries": []}

    # Check comparative
    if any(w in query_lower for w in COMPARE_WORDS):
        # Extract the two things being compared
        return {**state, "intent": "comparative", "strategy": "hybrid",
                "refined_query": query, "sub_queries": []}

    # Default: factual with hybrid search
    return {**state, "intent": "factual", "strategy": "hybrid",
            "refined_query": query, "sub_queries": []}


# ═══════════════════════════════════════════════════════════════════
#  Node 2: Retriever — ChromaDB + BM25 (no LLM call)
# ═══════════════════════════════════════════════════════════════════

def retrieve_node(state: RAGState) -> RAGState:
    query = state["refined_query"]
    logger.info(f"[Retrieve] Searching: {query[:60]}...")

    settings = get_settings()
    results = hybrid_search(query, top_k=settings.top_k)

    # Build context with token budget
    ctx_parts, sources = [], []
    total_chars = 0
    for i, (doc, score) in enumerate(results, 1):
        src = doc.metadata.get("source", "Unknown")
        chunk = doc.page_content[:600]
        if total_chars + len(chunk) > MAX_CONTEXT_CHARS:
            break
        ctx_parts.append(f"[Source {i}: {src}]\n{chunk}")
        total_chars += len(chunk)
        sources.append({"content": doc.page_content[:200], "source": src, "relevance": round(score, 4)})

    context = "\n\n---\n\n".join(ctx_parts) if ctx_parts else "No relevant medical information found."
    logger.info(f"[Retrieve] {len(sources)} sources, {total_chars} chars")

    return {**state, "context": context, "sources": sources}


# ═══════════════════════════════════════════════════════════════════
#  Node 3: Synthesizer — 1 LLM call (the main one)
# ═══════════════════════════════════════════════════════════════════

SYNTH_PROMPT = """You are a medical knowledge assistant. Answer using ONLY the context below.

RULES:
1. Use ONLY the provided context. Never invent medical facts.
2. Cite sources as [Source N].
3. If context lacks the answer, say "I don't have information about this in my knowledge base."
4. Be concise but thorough.
5. End with: "⚕️ This is for educational reference only, not medical advice."

Context:
{context}
"""

def synthesize_node(state: RAGState) -> RAGState:
    logger.info("[Synthesize] Generating answer...")

    if state["intent"] == "conversational":
        return {**state, "answer": "Hello! I'm your Medical Knowledge Assistant. Ask me about diseases, medications, drug interactions, treatment protocols, or emergency procedures. How can I help?"}

    llm = get_llm()
    safe_context = state["context"][:MAX_CONTEXT_CHARS]
    prompt = SYNTH_PROMPT.format(context=safe_context)

    try:
        resp = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=state["query"][:300])])
        return {**state, "answer": resp.content.strip()}
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        return {**state, "answer": f"I encountered an error: {str(e)}"}


# ═══════════════════════════════════════════════════════════════════
#  Node 4: Hallucination Guard — lightweight LLM call
# ═══════════════════════════════════════════════════════════════════

GUARD_PROMPT = """Is every medical claim in the ANSWER supported by the CONTEXT? 
Reply JSON only: {{"is_grounded": true/false}}

CONTEXT: {context}

ANSWER: {answer}"""

def guard_node(state: RAGState) -> RAGState:
    # Skip guard for conversational or empty context
    if (state["intent"] == "conversational" or
        not state["context"] or
        state["context"].startswith("No relevant")):
        return {**state, "is_grounded": True}

    logger.info("[Guard] Checking hallucination...")
    time.sleep(RATE_LIMIT_DELAY_SEC)

    llm = get_llm()
    try:
        resp = llm.invoke([
            SystemMessage(content="Verify factual accuracy. JSON only."),
            HumanMessage(content=GUARD_PROMPT.format(
                context=state["context"][:MAX_GUARD_CONTEXT_CHARS],
                answer=state["answer"][:MAX_GUARD_ANSWER_CHARS])),
        ])
        r = json.loads(resp.content.strip())
        grounded = r.get("is_grounded", True)
        if not grounded:
            state["answer"] += "\n\n⚠️ *Some information may not be fully verified. Please consult a healthcare professional.*"
        return {**state, "is_grounded": grounded}
    except Exception as e:
        logger.warning(f"Guard failed (non-critical): {e}")
        return {**state, "is_grounded": True}


# ═══════════════════════════════════════════════════════════════════
#  Node 5: Finalize
# ═══════════════════════════════════════════════════════════════════

def finalize_node(state: RAGState) -> RAGState:
    elapsed = (time.time() - state["start_time"]) * 1000
    logger.info(f"[Finalize] Done in {elapsed:.0f}ms")
    return {**state, "time_ms": round(elapsed, 2)}


# ─── Routing ────────────────────────────────────────────────────────

def should_retrieve(state: RAGState) -> str:
    return "synthesize" if state["intent"] == "conversational" else "retrieve"

def should_guard(state: RAGState) -> str:
    return "finalize" if state["intent"] == "conversational" else "guard"


# ─── Build Graph ────────────────────────────────────────────────────

def build_pipeline():
    wf = StateGraph(RAGState)
    wf.add_node("analyze", analyze_node)
    wf.add_node("retrieve", retrieve_node)
    wf.add_node("synthesize", synthesize_node)
    wf.add_node("guard", guard_node)
    wf.add_node("finalize", finalize_node)

    wf.set_entry_point("analyze")
    wf.add_conditional_edges("analyze", should_retrieve,
                             {"retrieve": "retrieve", "synthesize": "synthesize"})
    wf.add_edge("retrieve", "synthesize")
    wf.add_conditional_edges("synthesize", should_guard,
                             {"guard": "guard", "finalize": "finalize"})
    wf.add_edge("guard", "finalize")
    wf.add_edge("finalize", END)

    return wf.compile()


# ─── Execute ────────────────────────────────────────────────────────

def run_query(query: str, session_id: Optional[str] = None) -> dict[str, Any]:
    pipeline = build_pipeline()
    history = _get_history(session_id) if session_id else []

    state: RAGState = {
        "query": query, "session_id": session_id or "", "chat_history": history,
        "intent": "", "strategy": "", "sub_queries": [], "refined_query": query,
        "context": "", "sources": [], "answer": "", "is_grounded": True,
        "start_time": time.time(), "time_ms": 0.0,
    }

    result = pipeline.invoke(state)

    if session_id:
        _save_history(session_id, query, result.get("answer", ""))

    return dict(result)
