# rag/retriever.py

import warnings
warnings.filterwarnings("ignore")

from embedder import load_vector_store  # ✅ absolute import

def get_retriever(store_path: str = "vectorstore", k: int = 3):  # ✅ no ../
    """
    Loads FAISS vector store and returns a retriever object.
    k = number of chunks to retrieve per query
    """

    vector_store = load_vector_store(store_path)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    print(f"✅ Retriever ready — will fetch top {k} chunks per query")
    return retriever


def retrieve_chunks(query: str, store_path: str = "vectorstore", k: int = 3):
    """
    Takes a query string and returns relevant chunks as plain text.
    This is what generator.py will call directly.
    """

    retriever = get_retriever(store_path, k)
    docs = retriever.invoke(query)

    chunks_text = [doc.page_content for doc in docs]

    return chunks_text


# Quick test
if __name__ == "__main__":

    test_queries = [
        "Where is Aerele located?",
        "What technologies does Aerele use?",
        "What is ERPNext?"
    ]

    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        print("-" * 40)
        results = retrieve_chunks(query)
        for i, chunk in enumerate(results):
            print(f"Chunk {i+1}: {chunk[:100]}...")