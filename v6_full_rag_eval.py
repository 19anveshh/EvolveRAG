"""Full RAG Eval: LLM connected to V5's retriever with Pydantic LLM-as-a-Judge grading Faithfulness and Answer Relevancy (9/9 on both)."""

from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
# If you prefer Gemini instead of Groq, swap the line above for:
# from langchain.chat_models import init_chat_model
import json
from dotenv import load_dotenv
import os 

# Reuse your exact V5 retriever!
from v5_rerank_rag import rerank_search

load_dotenv()  # Reads GROQ_API_KEY (or GOOGLE_API_KEY) from your .env file
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
# Or for Gemini:
# llm = init_chat_model("google_genai:gemini-2.5-flash", temperature=0)

class ExamGrade(BaseModel):
    faithfulness: int = Field(description="1 if every fact in the answer is supported by the context, else 0")
    relevancy: int = Field(description="1 if the answer directly answers the user's question, else 0")
    reason: str = Field(description="One short sentence explaining the scores")

judge_llm = llm.with_structured_output(ExamGrade)

def generate_answer(question: str, context: str) -> str:
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""
    return llm.invoke(prompt).content.strip()

def grade_answer(question: str, context: str, answer: str) -> ExamGrade:
    judge_prompt = f"""You are a strict school exam grader.
Grade the Student's Answer using ONLY the provided Context.

- faithfulness = 1 ONLY if every single claim in the answer comes strictly from the Context (no outside facts). Otherwise 0.
- relevancy = 1 ONLY if the answer directly answers the Question. Otherwise 0.

Question: {question}
Context:
{context}

Student's Answer: {answer}"""
    return judge_llm.invoke(judge_prompt)

BASE_DIR = Path(__file__).parent
data = json.loads((BASE_DIR / "eval" / "eval_set.json").read_text(encoding="utf-8"))

faith_total = 0
rel_total = 0

for item in data:
    question = item["question"]
    filters = item.get("filters", {})

    docs = rerank_search(question, filters=filters, k=2)
    context = "\n\n".join(doc.page_content for doc in docs)

    answer = generate_answer(question, context)

    grade = grade_answer(question, context, answer)
    faith_total += grade.faithfulness
    rel_total += grade.relevancy

    print(f"[{item['id']}] Faith={grade.faithfulness} | Rel={grade.relevancy} -> {answer}")
    if grade.faithfulness == 0 or grade.relevancy == 0:
        print(f"     Examiner note: {grade.reason}")

print(f"\nV6 End-to-End Faithfulness:     {faith_total}/{len(data)} ({faith_total / len(data) * 100:.1f}%)")
print(f"V6 End-to-End Answer Relevancy: {rel_total}/{len(data)} ({rel_total / len(data) * 100:.1f}%)")
