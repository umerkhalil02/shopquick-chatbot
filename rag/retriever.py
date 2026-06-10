"""
RAG Retriever — given a user query, returns the most relevant policy chunks.
"""

import chromadb
from rag.constants import constants
from sentence_transformers import SentenceTransformer

chroma_client = chromadb.PersistentClient(path="./chroma_store")
collection = chroma_client.get_or_create_collection(name="policy_docs")
# Must be the same model used in ingest.py
embedding_model = SentenceTransformer(constants.get("embedding_model"))


def retrieve(query: str, top_k: int = 3) -> str:
    """
    Embeds the query and retrieves the top_k most relevant policy chunks.
    Returns them as a single string to inject into the LLM prompt as context.
    """

    query_embedding = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    chunks = results["documents"][0]  # list of top_k matching chunks

    if not chunks:
        return ""

    context = "\n\n---\n\n".join(chunks)
    return context