# 🏥 Medical Knowledge Assistant — Agentic RAG System

> A production-grade **Agentic RAG system** for medical Q&A powered by **LangGraph multi-agent orchestration**, **ChromaDB hybrid search**, and a **hallucination guard** — with a ChatGPT-style conversational interface.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-00A67E?style=flat)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-FF6F00?style=flat)](https://www.trychroma.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)](https://docker.com)

---

## 🎯 What It Does

Upload medical documents (clinical guidelines, drug references, emergency protocols) → Ask questions in plain English → Get **cited, verified answers** grounded in the source documents.

**Not just simple RAG** — this system uses **4 intelligent agents** that decide retrieval strategy, search with hybrid methods, generate cited answers, and verify factual accuracy.

---

## 🏗️ Architecture

```
"What are the drug interactions with Warfarin?"
        │
        ▼
┌─────────────────────────────┐
│  Agent 1: Query Analyzer    │  Rule-based intent classification
│  (instant, no LLM call)     │  Detects: factual / comparative / conversational
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Agent 2: Smart Retriever   │  ChromaDB vector search (semantic)
│  (hybrid search)            │  + BM25 keyword search (exact terms)
│                             │  + Reciprocal Rank Fusion (combines both)
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Agent 3: Medical           │  Generates answer with [Source N] citations
│  Synthesizer (LLM)          │  Uses ONLY retrieved context, never invents
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Agent 4: Hallucination     │  Validates every medical claim
│  Guard (LLM)                │  Flags unsupported claims with ⚠️
└──────────────┬──────────────┘
               ▼
       Verified Answer with Citations
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **4-Agent LangGraph Pipeline** | Query Analyzer → Retriever → Synthesizer → Hallucination Guard |
| 🔀 **Hybrid Search** | ChromaDB vector + BM25 keyword + Reciprocal Rank Fusion |
| 🛡️ **Hallucination Guard** | Every answer verified against source documents |
| 💬 **ChatGPT-style UI** | Animated chat interface with typing indicators |
| 📎 **Upload Button** | Upload medical docs with green success confirmation |
| 📚 **Pre-loaded Knowledge** | 4 medical reference documents auto-ingested on first startup |
| 🔁 **Conversation Memory** | Session-based multi-turn conversations |
| 🐳 **Docker Ready** | One-command deployment |

---

## 📚 Pre-loaded Medical Documents

| Document | Topics Covered |
|----------|---------------|
| `diabetes_management.txt` | Type 2 Diabetes diagnosis, Metformin, SGLT2 inhibitors, insulin therapy, monitoring |
| `hypertension_guidelines.txt` | BP classification, ACE inhibitors, ARBs, CCBs, thiazides, special populations |
| `drug_interactions.txt` | Warfarin + NSAIDs, Metformin + contrast dye, SSRIs + MAOIs, food-drug interactions |
| `emergency_protocols.txt` | STEMI, anaphylaxis, asthma exacerbation, DKA, acute ischemic stroke |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.11+ |
| **LLM** | Groq (Llama 3.1 8B) — swappable to OpenAI |
| **Agent Orchestration** | LangGraph (StateGraph with conditional routing) |
| **RAG Framework** | LangChain |
| **Vector Database** | ChromaDB (persistent storage) |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` |
| **Keyword Search** | BM25 with Reciprocal Rank Fusion |
| **API** | FastAPI + Uvicorn |
| **Frontend** | Vanilla HTML/CSS/JS (self-contained, zero dependencies) |
| **Container** | Docker + Docker Compose |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [Groq API Key](https://console.groq.com) (free tier works)

### Setup & Run

```bash
# Clone
git clone https://github.com/ultimate-kiran/Medical_Knowledge_Assistant.git
cd Medical_Knowledge_Assistant

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env → paste your GROQ_API_KEY

# Run
uvicorn app.main:app --reload --port 8001
```

Open **http://localhost:8001** → Sample medical docs auto-ingest → Start asking questions!

### Run with Docker

```bash
docker-compose up --build
```

---

## 📋 Sample Questions to Try

| Icon | Question |
|------|----------|
| 💊 | What is the first-line treatment for Type 2 Diabetes? |
| ⚠️ | What are the drug interactions with Warfarin? |
| 🚨 | What is the emergency protocol for anaphylaxis? |
| ⚖ | Compare ACE Inhibitors vs ARBs for hypertension |
| 💉 | When should insulin be started in diabetes? |
| 🫁 | What is the DKA treatment protocol? |
| 🤰 | Is Budesonide safe during pregnancy for asthma? |
| 💊 | Can a diabetic patient take Metformin before a CT scan? |

---

## 📁 Project Structure

```
├── agents/
│   └── orchestrator.py      # LangGraph pipeline (all 4 agents)
│
├── app/
│   ├── main.py              # FastAPI entry + auto-ingestion on startup
│   ├── config.py            # Environment configuration
│   ├── models.py            # Pydantic request/response schemas
│   └── routes.py            # API endpoints (/query, /ingest, /health)
│
├── chains/
│   ├── ingestion.py         # Document loading + chunking pipeline
│   └── search.py            # Hybrid search (vector + BM25 + RRF)
│
├── tools/
│   └── vectorstore.py       # ChromaDB operations
│
├── static/
│   └── index.html           # ChatGPT-style medical chat UI
│
├── sample_docs/             # Pre-loaded medical reference documents
│   ├── diabetes_management.txt
│   ├── hypertension_guidelines.txt
│   ├── drug_interactions.txt
│   └── emergency_protocols.txt
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/query` | Ask a medical question |
| `POST` | `/api/v1/ingest` | Upload medical documents (PDF/TXT) |
| `GET` | `/api/v1/health` | Health check + indexed document count |
| `GET` | `/docs` | Interactive Swagger UI |

### Example API Call

```bash
curl -X POST "http://localhost:8001/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the first-line treatment for diabetes?"}'
```

---

## 🧠 How It Works

### Why Agentic RAG (Not Simple RAG)?

| Simple RAG | This Agentic RAG |
|---|---|
| Always retrieves for every query | Agent decides if retrieval is needed |
| Only vector search | Hybrid: vector + keyword + rank fusion |
| Blindly trusts LLM output | Hallucination guard verifies every answer |
| No memory | Session-based conversation memory |
| Same strategy for everything | Agent picks strategy based on intent |

### Hybrid Search

```
Query: "Warfarin drug interactions"

Vector Search (semantic)         BM25 Search (keyword)
"anticoagulant medication        Documents with exact words
 interaction warnings"           "warfarin" and "interactions"
           │                              │
           └──────────┬───────────────────┘
                      ▼
           Reciprocal Rank Fusion
           Best of both → most relevant results
```

### Rate Limit Handling (Groq Free Tier)

- Query Analyzer is **rule-based** (no LLM call, instant)
- Context truncated to **3,000 chars** per LLM call
- **1-second delay** between LLM calls
- `max_tokens` capped at **512**

---

## 🔑 Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Groq API key (required) | — |
| `LLM_PROVIDER` | `groq` or `openai` | `groq` |
| `MODEL_NAME` | LLM model name | `llama-3.1-8b-instant` |
| `EMBEDDING_MODEL` | HuggingFace model | `all-MiniLM-L6-v2` |
| `CHROMA_PERSIST_DIR` | ChromaDB storage path | `./chroma_data` |
| `COLLECTION_NAME` | Collection name | `medical_knowledge` |
| `TOP_K` | Number of search results | `5` |
| `CHUNK_SIZE` | Text chunk size | `800` |

---

## 📄 License

This project is open source under the [MIT License](LICENSE).

---

## 👤 Author

**Kiran D**
- GitHub: [@ultimate-kiran](https://github.com/ultimate-kiran)
- Email: kirankiren001@gmail.com

---

*Built with ❤️ using LangGraph, LangChain, ChromaDB, Groq, and FastAPI*
