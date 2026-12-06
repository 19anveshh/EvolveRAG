"""Rerank RAG: local CrossEncoder re-ranks the top-6 hybrid shortlist to top-2, with per-query latency tracking (0.944 MRR, ~213 ms/query)."""

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
import json
import re
import time

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "doc_title"),
        ("##", "section"),
    ],
    strip_headers=False,
)

BASE_DIR = Path(__file__).parent
folder = BASE_DIR / "data"
md_files = list(folder.rglob("*.md"))

chunks = []
for file in md_files:
    name = file.name.lower()
    year = 2025 if "2025" in name else 2026

    if "hr" in name:
        category = "hr"
    elif "error" in name:
        category = "tech"
    else:
        category = "billing"

    raw_text = file.read_text(encoding="utf-8")
    section_chunks = header_splitter.split_text(raw_text)

    for chunk in section_chunks:
        chunk.metadata["source"] = file.name
        chunk.metadata["category"] = category
        chunk.metadata["year"] = year
        chunks.append(chunk)

print("Total clean section chunks:", len(chunks))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9-]+", text.lower())

tokenized_chunks = [tokenize(chunk.page_content) for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks, k1=1.5, b=0.75)

# CrossEncoder reads each (question, chunk) pair side-by-side to re-rank the shortlist
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def matches_stickers(doc: Document, filters: dict) -> bool:
    return all(doc.metadata.get(key) == val for key, val in filters.items())

def hybrid_search(question: str, filters: dict, k: int = 6, fetch_k: int = 6) -> list[Document]:
    faiss_docs = vector_store.similarity_search(
        query=question,
        k=fetch_k,
        filter=filters or None,
    )

    bm25_scores = bm25.get_scores(tokenize(question))
    valid_indices = [
        i for i, c in enumerate(chunks)
        if matches_stickers(c, filters) and bm25_scores[i] > 0
    ]
    top_indices = sorted(valid_indices, key=lambda i: bm25_scores[i], reverse=True)[:fetch_k]
    bm25_docs = [chunks[i] for i in top_indices]

    rrf_scores = {}
    doc_lookup = {}

    for rank, doc in enumerate(faiss_docs):
        key = (doc.metadata["source"], doc.page_content)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)
        doc_lookup[key] = doc

    for rank, doc in enumerate(bm25_docs):
        key = (doc.metadata["source"], doc.page_content)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)
        doc_lookup[key] = doc

    ranked_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:k]
    return [doc_lookup[key] for key in ranked_keys]

def rerank_search(question: str, filters: dict, k: int = 2) -> list[Document]:
    candidates = hybrid_search(question, filters=filters, k=6)
    if not candidates:
        return []

    pairs = [(question, doc.page_content) for doc in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:k]]

if __name__ == "__main__":
    eval_files = list((BASE_DIR / "eval").rglob("*.json"))

    for json_file in eval_files:
        data = json.loads(json_file.read_text(encoding="utf-8"))

        hits = 0
        mrr_total = 0.0
        total_ms = 0.0

        for item in data:
            question = item["question"]
            filters = item.get("filters", {})

            start = time.perf_counter()
            result = rerank_search(question, filters=filters, k=2)
            total_ms += (time.perf_counter() - start) * 1000

            found = False
            for rank, doc in enumerate(result):
                same_source = doc.metadata["source"] == item["expected_source"]
                has_keyword = item["expected_keyword"].lower() in doc.page_content.lower()

                if same_source and has_keyword:
                    hits += 1
                    mrr_total += 1 / (rank + 1)
                    print(f"PASS [{item['id']}] (Rank {rank + 1}) -> {question}")
                    found = True
                    break

            if not found:
                print(f"FAIL [{item['id']}] -> {question}")

        print(f"\nV5 Reranked+Hybrid Hit Rate: {hits}/{len(data)} ({hits / len(data) * 100:.1f}%)")
        print(f"V5 Reranked+Hybrid MRR:      {mrr_total / len(data):.3f}")
        print(f"Avg Retrieval Latency:       {total_ms / len(data):.1f} ms / query")
