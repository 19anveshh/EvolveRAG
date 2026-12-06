# EvolveRAG

**EvolveRAG** is my first end-to-end, evaluation-driven RAG project—built to move past "tutorial Naive RAG" and measure, step by step, how each retrieval and generation upgrade actually impacts accuracy, ranking quality, latency, and hallucination safety.

Instead of wrapping everything in a black-box framework, I built the core retrieval fusion, tokenization, metadata filtering, and evaluation harness from scratch in Python (using minimal LangChain wrappers only for document objects, text splitters, and the FAISS vector index), benchmarking every single change against the same golden test set from **V1 to V7**.

---

## Live Studio Demo (V1 Naive vs. V6 Full Pipeline)

Comparing **V1 (FAISS only)** against **V6 (Pre-Filter + BM25 + FAISS + RRF + Cross-Encoder + Pydantic Judge)** on the same paraphrased query (`"Do charities get a cheaper subscription price?"`):

| V1 Naive Baseline | V6 Full Pipeline + LLM Judge |
| :---: | :---: |
| ![V1 Naive RAG Baseline](assets/demo_v1_baseline.png) | ![V6 Full Pipeline with Judge](assets/demo_v6_full.png) |

## System Architecture (V6 / V7 Pipeline)

```mermaid
flowchart LR
    Q["User Query + Filters"] --> PF["Metadata Pre-Filter"]
    PF --> F["FAISS Dense (all-MiniLM)"]
    PF --> B["BM25 Lexical (score > 0)"]
    F --> RRF["RRF Fusion (Top 6)"]
    B --> RRF
    RRF --> CE["Cross-Encoder Reranker"]
    CE --> CUT["Layer 1: Score Cutoff (-11.0)"]
    CUT --> LLM["LLM + Layer 2 Refusal"]
    LLM --> J["Pydantic Judge (Faithfulness & Relevancy)"]
```

---

## How I Built This (Transparency & Ownership)

- **Built & benchmarked hands-on (V1 – V6 Core Engine):**
  - Designed the 4-document multi-file corpus (`data/`) and the 9-question golden eval set (`eval/eval_set.json`) to expose real RAG failure modes (exact error codes, 2025 vs. 2026 policy collisions, and paraphrased/table lookups).
  - Implemented the automated **Hit Rate** and **MRR** evaluation harness, hyphen-preserving BM25 tokenization, **Reciprocal Rank Fusion (RRF)**, zero-score BM25 candidate filtering, metadata pre-filtering, structure-aware header chunking, local Cross-Encoder re-ranking, and structured Pydantic **LLM-as-a-Judge** grading.
- **AI-assisted scaffolding (V7 & Studio UI):**
  - After building and proving the V1–V6 retrieval and evaluation pipeline myself, I used AI pair-programming (Gemini and local Hermes with NVIDIA Nemotron) to accelerate scaffolding the V7 production wrapper (`v7_production_rag.py`) and the interactive FastAPI + HTML/JS visualizer (`app.py` and `frontend/index.html`) so the pipeline could be inspected and demoed live on localhost.

---

## Measured Progression: From V1 Baseline to V7

Every version was evaluated against the exact same 9-question golden eval set (`k=2`):

| Version | What Was Added | Chunks | Hit Rate | MRR | Faithfulness | Answer Relevancy | Key Improvement / Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1_naive_rag.py` | Naive RAG (FAISS + `all-MiniLM-L6-v2`) | 14 | 8/9 (88.9%) | 0.722 | — | — | Baseline: missed `q9` completely; 3 queries stuck at Rank 2 |
| `v2_hybrid_rag.py` | + BM25 (`BM25Okapi`) + custom RRF Fusion | 14 | 9/9 (100.0%) | 0.778 | — | — | Hit Rate jumped `88.9% -> 100%`; MRR `+0.056` (`q9` rescued) |
| `v3_metadata_rag.py` | + Metadata Pre-Filtering (`category`, `year`) + Zero-Score BM25 Guard | 14 | 9/9 (100.0%) | 0.889 | — | — | MRR `+0.111`; stopped 2025/2026 HR collisions (`q5`, `q6` -> Rank 1) |
| `v4_structure_rag.py` | + Structure-Aware Splitting (`MarkdownHeaderTextSplitter`, `strip_headers=False`) | 9 | 9/9 (100.0%) | 0.889 | — | — | Cut 14 fragmented chunks -> 9 clean sections; fixed `q1` (`ERR-504-GW` -> Rank 1) |
| `v5_rerank_rag.py` | + Local Cross-Encoder Re-ranker (`ms-marco-MiniLM-L-6-v2`, ~213 ms/query CPU) | 9 | 9/9 (100.0%) | 0.944 | — | — | Peak retrieval: **+30.7% MRR lift vs. V1** (`0.722 -> 0.944`), 8/9 at Rank 1 |
| `v6_full_rag_eval.py` | + Groq LLM (`openai/gpt-oss-120b`) + Pydantic LLM-as-a-Judge | 9 | 9/9 (100.0%) | 0.944 | 9/9 (100.0%) | 9/9 (100.0%) | Zero hallucinations; 100% grounded and relevant answers |
| `v7_production_rag.py` | + Multi-format ingestion (`.md`/`.txt`/`.pdf`), auto-metadata, rate limiting, and 2-layer refusal (`-11.0` cutoff + LLM guardrail) | 9 | 8/9 (88.9%) | 0.889 | 8/9 (88.9%) | 8/9 (88.9%) | Caught **2/2 out-of-scope traps**; exposed a real Precision vs. Recall cutoff trade-off |

---

## What Improved & Engineering Lessons Learned

1. **V1 -> V2 (`0.722 -> 0.778` MRR, `88.9% -> 100%` Hit Rate):** Dense vectors alone struggled with exact codes (`ERR-504-GW`, `POL-409`) and missed `q9`. Adding `BM25Okapi` with a hyphen-preserving regex tokenizer (`[a-z0-9-]+`) and fusing ranks via RRF (`1 / (60 + rank)`) immediately rescued the missed query.
2. **V2 -> V3 (`0.778 -> 0.889` MRR):** Adding `category` and `year` pre-filtering stopped 2025 HR policies from outranking 2026 HR policies on `q5` and `q6`. Equally important: filtering out `bm25_scores[i] == 0` candidates before RRF prevented irrelevant zero-overlap chunks from receiving free rank points.
3. **V3 -> V4 (`14 -> 9` clean chunks):** Replacing fixed 250-character splitting with `MarkdownHeaderTextSplitter(strip_headers=False)` stopped mid-section cuts, kept the pricing table intact, and pushed `q1` (`ERR-504-GW`) to Rank 1 while revealing a minor RRF tie on `q3`.
4. **V4 -> V5 (`0.889 -> 0.944` MRR):** Re-ranking the top-6 hybrid shortlist with a local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) broke the `q3` RRF tie and pushed 8 out of 9 queries to Rank 1 at ~213 ms/query on CPU.
5. **V5 -> V6 (`9/9` Faithfulness & Answer Relevancy):** Wiring the V5 retriever into an LLM with a strict Pydantic-structured LLM-as-a-Judge confirmed 100% grounded answers across all 9 queries.
6. **V6 -> V7 (2-Layer Hallucination Defense & Threshold Trade-off):** Testing two out-of-scope trap questions (*"NovaTech office Wi-Fi password"* and *"2024 Cricket World Cup"*) showed how a `-11.0` Cross-Encoder cutoff blocks unrelated queries at **Layer 1** (saving LLM tokens) while the strict prompt guardrail blocks in-domain unanswerable queries at **Layer 2** (`"I don't know"`). It also exposed a genuine production trade-off: the compact 22M-parameter CPU Cross-Encoder scored the heavy paraphrase `q9` (*"charities"* -> *"Non-profit"*) at `-11.316` vs. the Cricket trap at `-11.106`—demonstrating why strict retriever cutoffs trade paraphrase recall for token savings unless paired with a larger reranker (e.g., `bge-reranker-v2-m3`).

---

## Tech Stack

- **Core Retrieval & Evals:** Python, `FAISS`, `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`), `pydantic`
- **Document & LLM Wrappers:** `langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-groq`, `pypdf`
- **Local Demo UI:** `FastAPI`, `Uvicorn`, vanilla HTML/CSS/JS (`frontend/index.html`)
- **Environment:** `uv` (`pyproject.toml`, `uv.lock`)

---

## Quickstart (`uv`)

```bash
git clone https://github.com/19anveshh/EvolveRAG.git
cd EvolveRAG
uv sync
