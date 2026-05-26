# main.py

from rag.retriever import retrieve
from rag.generator import generate_answer

print("🤖 Gemini RAG Chatbot Started!")
print("Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    # Retrieve chunks
    chunks = retrieve(query)

    # Generate answer
    answer = generate_answer(query, chunks)

    print(f"\nBot: {answer}\n")