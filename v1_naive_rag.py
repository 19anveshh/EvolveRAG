"""Baseline RAG: dense-only FAISS retrieval with Hit Rate & MRR auto-eval (88.9% hit rate, 0.722 MRR; missed q9)."""

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import json

BASE_DIR = Path(__file__).parent
folder = BASE_DIR / "data"
md_files = list(folder.rglob("*.md"))

# Load all 4 markdown docs as LangChain Documents
documents = []
for file in md_files:
    documents.append(
        Document(
            page_content=file.read_text(encoding="utf-8"),
            metadata={"source": file.name}
        )
    )

# Split docs into 250-char chunks with 100-char overlap for dense retrieval
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=100,
)
chunks = splitter.split_documents(documents=documents)
print("Total chunks:", len(chunks))

# Dense-only retrieval — no keyword fallback yet, which is why q9 was missed
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

# Grade Top-2 retrieval against eval_set.json using source match + keyword check
eval_files = list((BASE_DIR / "eval").rglob("*.json"))

for json_file in eval_files:
    data = json.loads(json_file.read_text(encoding="utf-8"))

    hits = 0
    mrr_total = 0.0

    for item in data:
        question = item["question"]
        result = vector_store.similarity_search(query=question, k=2)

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

    print(f"\nV1 Baseline Hit Rate: {hits}/{len(data)} ({hits / len(data) * 100:.1f}%)")
    print(f"V1 Baseline MRR:      {mrr_total / len(data):.3f}")
