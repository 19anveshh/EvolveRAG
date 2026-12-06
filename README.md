# EvolveRAG

A step-by-step RAG evaluation lab that benchmarks retrieval and generation quality across six incremental versions. It starts from a basic dense FAISS baseline (V1) and evolves to a pre-filtered, structure-aware, BM25 + FAISS hybrid retriever with Cross-Encoder re-ranking and a Pydantic LLM-as-a-Judge evaluator (V6).

## Dataset & Eval Design

The lab uses four realistic company markdown docs plus a nine-question golden eval set engineered to test three failure modes:

- Exact error/policy codes (`ERR-504-GW`, `POL-409`)
- Year/category collisions (2025 vs. 2026 HR policies)
- Semantic and table lookups

| File | Purpose |
|------|---------|
| `data/hr_policy_2025.md` | HR policy document, 2025 |
| `data/hr_policy_2026.md` | HR policy document, 2026 |
| `data/error_codes.md` | Technical error codes |
| `data/pricing_faq.md` | Billing / pricing FAQ |
| `eval/eval_set.json` | 9-question golden eval set with expected source + keyword |

## Measured Benchmark Results

| Version | Upgrade | Chunks | Hit Rate | MRR | Faithfulness | Answer Relevancy |
|---------|---------|--------|----------|-----|--------------|------------------|
| `v1_naive_rag.py` | Naive RAG (FAISS + `all-MiniLM-L6-v2`) | 14 | 8/9 (88.9%) | 0.722 | — | — |
| `v2_hybrid_rag.py` | + BM25 (`BM25Okapi`) + Hybrid RRF Fusion | 14 | 9/9 (100.0%) | 0.778 | — | — |
| `v3_metadata_rag.py` | + Metadata Pre-Filtering (`category`, `year`) + Zero-Score BM25 Guard | 14 | 9/9 (100.0%) | 0.889 | — | — |
| `v4_structure_rag.py` | + Structure-Aware Splitting (`MarkdownHeaderTextSplitter`, `strip_headers=False`) | 9 | 9/9 (100.0%) | 0.889 | — | — |
| `v5_rerank_rag.py` | + Local Cross-Encoder Re-ranker (`ms-marco-MiniLM-L-6-v2`, ~213 ms/query CPU) | 9 | 9/9 (100.0%) | 0.944 | — | — |
| `v6_full_rag_eval.py` | + End-to-End LLM + Pydantic LLM-as-a-Judge | 9 | 9/9 (100.0%) | 0.944 | 9/9 (100.0%) | 9/9 (100.0%) |

### Key Takeaways

- Hit Rate alone hides ranking issues. V1 hit 88.9%, but MRR (0.722) exposed three Rank-2 misses that Hit Rate treated the same as Rank-1 hits.
- Filtering zero-score BM25 candidates before RRF prevents irrelevant chunks from getting free rank points, lifting MRR from 0.778 to 0.889.
- Structure-aware splitting reduced 14 fragmented chunks to 9 clean sections and fixed `q1`. Cross-Encoder re-ranking broke RRF ties to reach 0.944 MRR.

## Quickstart

Clone the repo:

```bash
git clone https://github.com/19anveshh/EvolveRAG.git
cd EvolveRAG
```

Sync dependencies with `uv`:

```bash
uv sync
```

Copy `.env.example` to `.env` and add your `GROQ_API_KEY` (needed only for `v6_full_rag_eval.py`):

```bash
cp .env.example .env
```

Run any version:

```bash
uv run python v1_naive_rag.py
uv run python v2_hybrid_rag.py
uv run python v3_metadata_rag.py
uv run python v4_structure_rag.py
uv run python v5_rerank_rag.py
uv run python v6_full_rag_eval.py
```

## Version Summary

| Version | What changed |
|---------|--------------|
| V1 | Dense-only FAISS retrieval; baseline Hit Rate and MRR auto-eval |
| V2 | Added BM25 keyword search fused with FAISS via Reciprocal Rank Fusion |
| V3 | Added metadata pre-filtering (`category`, `year`) and zero-score BM25 guard |
| V4 | Switched from fixed-size character splitting to markdown header-based splitting |
| V5 | Added a local Cross-Encoder to re-rank the top-6 hybrid shortlist down to top-2 |
| V6 | Connected an LLM to the V5 retriever and added Pydantic LLM-as-a-Judge grading Faithfulness and Answer Relevancy |
