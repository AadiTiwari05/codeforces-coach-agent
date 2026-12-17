# Codeforces Coach Agent

An AI competitive programming coach that analyzes your Codeforces submission history, identifies weak topics and rating bands, retrieves targeted practice problems via hybrid RAG, and provides graduated hints (Nudge → Approach → Full Solution) with editorial citations.

## Architecture

- **Ingestion & Indexing (`src/ingest/`)**: Loads 500 Codeforces problems and editorials (`open-r1/codeforces`), splits each into `statement` / `idea` / `solution` chunks (1,500 chunks), embeds with `BAAI/bge-small-en-v1.5` into ChromaDB, and builds a `BM25Okapi` index.
- **Hybrid Retrieval (`src/rag/retriever.py`)**: Metadata-filtered Vector + BM25 search merged with Reciprocal Rank Fusion (RRF) and reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Agent Loop (`src/agent/loop.py`)**: Plan → Act → Observe function-calling loop on Groq (`openai/gpt-oss-120b`) with full tool-call tracing.
- **Tools (`src/tools/`)**: `get_user_submissions`, `analyze_weak_topics`, `search_problems`, and level-gated `get_hint` with citations.
- **Backend & UI (`src/api.py`, `ui/app.py`)**: FastAPI + Streamlit with live agent trace and citation viewer.
- **Guardrails (`evals/test_guardrails.py`)**: `pytest` + LLM-as-judge tests verifying Level 1 hints never leak solutions or code.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:
```env
GROQ_API_KEY=your_groq_key_here
```

Build the local index:
```bash
python src/ingest/fetch_cf.py
python src/ingest/chunk_index.py
```

Run the backend & UI:
```bash
uvicorn src.api:app --reload --port 8000
streamlit run ui/app.py
```

Run guardrail tests:
```bash
pytest evals/test_guardrails.py -v
```
