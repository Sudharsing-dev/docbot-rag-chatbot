# rag/generator.py

import warnings
warnings.filterwarnings("ignore")

import os
import sys
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

# Add rag/ folder to path
sys.path.append(str(Path(__file__).parent))
from retriever import retrieve_chunks

# Load API key
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(f"❌ GROQ_API_KEY not found! Looked in: {env_path}")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)


def generate_answer(query: str, store_path: str = "vectorstore"):
    """
    Main RAG pipeline:
    1. Retrieve relevant chunks
    2. Build context
    3. Send to Groq (LLaMA model)
    4. Return answer
    """

    print(f"\n🔍 Query: {query}")
    print("-" * 50)

    # Step 1: Retrieve relevant chunks
    print("⏳ Searching documents...")
    chunks = retrieve_chunks(query, store_path, k=3)

    # Step 2: Build context from chunks
    context = "\n\n".join(chunks)

    # Step 3: Create the prompt
    prompt = f"""You are a helpful assistant answering questions based on the given context.
Use only the provided context to answer. 
If the answer is not in the context, say "I don't have information about that."

Context:
{context}

Question: {query}

Answer:"""

    print("⏳ Sending to Groq (LLaMA)...")

    # Step 4: Call Groq API
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
  # free, fast LLaMA model
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=500
    )

    # Step 5: Extract answer
    answer = response.choices[0].message.content

    print("✅ Got answer!\n")
    print(f"Answer:\n{answer}")

    return answer


# Test it
if __name__ == "__main__":

    test_queries = [
        "Where is Aerele located?",
        "What is the internship stipend at Aerele?",
        "What technologies does Aerele use?",
        "What is ERPNext?"
    ]

    for query in test_queries:
        generate_answer(query)
        print("\n" + "=" * 50)