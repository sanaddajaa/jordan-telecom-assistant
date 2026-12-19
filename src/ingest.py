"""
ingest.py
Reads the knowledge files, splits them into Q&A chunks,
turns each chunk into a vector with bge-m3, and saves them in Chroma.
Run it again whenever you change the knowledge files.
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ---- Settings ----
ROOT = Path(__file__).resolve().parent.parent      # project folder
KNOWLEDGE_DIR = ROOT / "data" / "knowledge"
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "telecom_knowledge"
EMBED_MODEL = "BAAI/bge-m3"


def load_chunks():
    """Read every .md file and split it into one chunk per Q&A."""
    chunks = []
    for file in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = file.read_text(encoding="utf-8").replace("\r\n", "\n")
        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

        for i, block in enumerate(blocks):
            # The first block in each file is just the source/date note, not a Q&A
            if not block.startswith("السؤال"):
                continue
            chunks.append({
                "id": f"{file.stem}_{i}",
                "text": block,
                "source": file.name,
            })
    return chunks


def main():
    # 1 + 2: read and split
    chunks = load_chunks()
    print(f"Found {len(chunks)} chunks")
    print("Example chunk:\n", chunks[0]["text"], "\n")

    # 3: embed
    print("Loading bge-m3 (the first time it downloads about 2 GB)...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    # 4: save in Chroma
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)   # start fresh, so no duplicates
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    print(f"Saved {collection.count()} chunks to {DB_DIR}")


if __name__ == "__main__":
    main()