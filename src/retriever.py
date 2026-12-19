"""
retriever.py
Finds the knowledge chunks closest in meaning to a question.
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ---- Settings (must match ingest.py) ----
ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "telecom_knowledge"
EMBED_MODEL = "BAAI/bge-m3"

# Load the model and the database once, when this file is imported
model = SentenceTransformer(EMBED_MODEL, device="cpu")   # never let ZeroGPU take the model
import torch
print(f"[retriever] model on {model.device}, torch says GPU available: {torch.cuda.is_available()}")
client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(COLLECTION_NAME)


def search(query, k=3):
    """Return the k most similar chunks to the query."""
    query_vector = model.encode([query], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=query_vector, n_results=k)

    chunks = []
    for text, meta, distance in zip(result["documents"][0],
                                    result["metadatas"][0],
                                    result["distances"][0]):
        chunks.append({
            "text": text,
            "source": meta["source"],
            "score": round(1 - distance, 3),   # 1 = identical meaning, 0 = unrelated
        })
    return chunks


# ---- Quick test: runs only when you run this file directly ----
if __name__ == "__main__":
    test_questions = [
        "كيف أعرف رصيدي؟",                          # Arabic (MSA)
        "شو سعر الفايبر 200 ميجا؟",                  # Jordanian dialect
        "How can I check my remaining internet?",  # English
        "بدي باقة فيها نت كثير",                     # dialect, vague
    ]
    for q in test_questions:
        print("=" * 70)
        print("Q:", q)
        for r in search(q):
            preview = r["text"].replace("\n", " ")[:110]
            print(f"  [{r['score']}] ({r['source']}) {preview}...")