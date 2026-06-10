"""
RAG Ingestion Pipeline — Week 2-3 focus
Run this once to chunk, embed, and store the policy document in ChromaDB.
"""

import os
import chromadb
from rag.constants import constants
from sentence_transformers import SentenceTransformer

# Load the local embedding model (downloads once, then cached)
embedding_model = SentenceTransformer(constants.get("embedding_model"))
chroma_store_path = "./chroma_store"
chroma_client = chromadb.PersistentClient(path=chroma_store_path)
collection = chroma_client.get_or_create_collection(name="policy_docs")

POLICY_PATH = os.path.join(os.path.dirname(__file__), "../data/policy.txt")
CHUNK_SIZE = 660  # characters — experiment with this
CHUNK_OVERLAP = 110  # characters of overlap between chunks


def load_and_chunk(filepath: str) -> list[str]:
    with open(filepath, "r") as f:
        text = f.read()

    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP  # slide window with overlap

    print(f"Created {len(chunks)} chunks from {filepath}")
    return chunks


def embed_and_store(chunks: list[str]):
    print("Embedding and storing chunks...", "\n".join(chunks))

    # Encode all chunks at once — faster than one-by-one
    embeddings = embedding_model.encode(chunks, show_progress_bar=True).tolist()

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk],
            metadatas=[{"source": "policy.txt", "chunk_index": i}],
        )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")


if __name__ == "__main__":
    print("Starting ingestion pipeline. Please wait.")

    chunks = load_and_chunk(POLICY_PATH)
    embed_and_store(chunks)

    print("Ingestion complete. You can now run main.py.")
