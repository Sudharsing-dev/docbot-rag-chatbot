# rag/embedder.py

import warnings
warnings.filterwarnings("ignore")

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from loader import load_and_chunk

import os


def create_vector_store(
    chunks,
    store_path="vectorstore"
):
    """
    Create and save FAISS vector database.
    """

    print("⏳ Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("✅ Embedding model loaded!")

    # Create vector store
    print("⏳ Creating vector store...")

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Save vector store
    os.makedirs(store_path, exist_ok=True)

    vector_store.save_local(store_path)

    print(f"✅ Vector store saved at '{store_path}'")

    return vector_store


def load_vector_store(
    store_path="vectorstore"
):
    """
    Load saved FAISS vector store.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.load_local(
        store_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("✅ Vector store loaded!")

    return vector_store


# Test
if __name__ == "__main__":

    # Load chunks
    chunks = load_and_chunk(
        "data/sample.txt"
    )

    # Create vector store
    vector_store = create_vector_store(
        chunks
    )

    # Test search
    print("\n--- TEST SEARCH ---")

    results = vector_store.similarity_search(
        "Where is Aerele located?",
        k=2
    )

    for i, doc in enumerate(results):

        print(f"\nResult {i+1}:\n")

        print(doc.page_content)