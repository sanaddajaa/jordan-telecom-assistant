"""
rag.py
Answers a question using retrieved chunks + Gemini (Retrieval-Augmented Generation).
"""
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.retriever import search

load_dotenv()
client = genai.Client()                 # reads GEMINI_API_KEY from .env
MODEL = os.getenv("GEMINI_MODEL")

SYSTEM_PROMPT = """You are a customer service assistant for a Jordanian telecom company.
Rules:
- Answer ONLY using the information in the CONTEXT.
- If the answer is not in the CONTEXT, say you don't know and suggest calling customer service on 1234.
- Reply in the same language and style as the customer (Arabic, Jordanian dialect, or English).
- Keep answers short and clear. If there is a service code, always include it.
"""


def answer(question):
    # 1. Retrieve
    chunks = search(question, k=3)

    # 2. Build the prompt: context + question
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    prompt = f"CONTEXT:\n{context}\n\nCUSTOMER QUESTION:\n{question}"

    # 3. Generate
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    sources = sorted({c["source"] for c in chunks})
    return response.text, sources


if __name__ == "__main__":
    test_questions = [
        "كيف أعرف رصيدي؟",
        "شو سعر الفايبر 200 ميجا؟",
        "How can I check my remaining internet?",
        "كم سعر ايفون 17؟",          # not in our data, so it should say "I don't know"
    ]
    for q in test_questions:
        text, sources = answer(q)
        print("=" * 70)
        print("Q:", q)
        print("A:", text.strip())
        print("Sources:", ", ".join(sources))