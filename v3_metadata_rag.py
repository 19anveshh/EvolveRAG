"""Metadata RAG: category + year pre-filtering plus zero-score BM25 exclusion before RRF (0.889 MRR)."""

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import json
import re

BASE_DIR = Path(__file__).parent
folder = BASE_DIR / "data"
md_files = list(folder.rglob("*.md"))

documents = []
for file in md_files:
    name = file.name.lower()

    year = 2025 if "2025" in name else 2026

    if "hr" in name:
        category = "hr"
    elif "error" in name:
        category = "tech"
    else:
        category = "billing"

    documents.append(
        Document(
            page_content=file.read_text(encoding="utf-8"),
            metadata={
                "source": file.name,
                "category": category,
                "year": year,
            }
        )
    )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=100,
)
chunks = splitter.split_documents(documents=documents)
print("Total chunks:", len(chunks))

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

def matches_stickers(doc: Document, filters: dict) -> bool:
    return all(doc.metadata.get(key) == val for key, val in filters.items())

# Hybrid search with metadata pre-filtering; excludes zero-score BM25 candidates before RRF
def hybrid_search(question: str, filters: dict, k: int = 2, fetch_k: int = 6) -> list[Document]:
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

eval_files = list((BASE_DIR / "eval").rglob("*.json"))

for json_file in eval_files:
    data = json.loads(json_file.read_text(encoding="utf-8"))

    hits = 0
    mrr_total = 0.0

    for item in data:
        question = item["question"]
        filters = item.get("filters", {})
        result = hybrid_search(question, filters=filters, k=2)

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

    print(f"\nV3 Metadata+Hybrid Hit Rate: {hits}/{len(data)} ({hits / len(data) * 100:.1f}%)")
    print(f"V3 Metadata+Hybrid MRR:      {mrr_total / len(data):.3f}")
