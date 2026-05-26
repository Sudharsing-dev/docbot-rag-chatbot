# rag/loader.py

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

import os


def load_and_chunk(file_path: str):
    """
    Loads a .txt or .pdf file
    and splits it into chunks.
    """

    # Convert relative path → absolute path
    file_path = os.path.abspath(file_path)

    # Check file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    # Get extension
    ext = os.path.splitext(file_path)[1].lower()

    # Load file
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)

    elif ext == ".txt":
        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    else:
        raise ValueError(
            f"Unsupported file type: {ext}"
        )

    # Load documents
    documents = loader.load()

    print(f"✅ Loaded {len(documents)} page(s)")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    print(f"✅ Split into {len(chunks)} chunks")

    return chunks


# Test
if __name__ == "__main__":

    chunks = load_and_chunk("data/sample.txt")

    print("\n--- First Chunk ---\n")

    print(chunks[0].page_content)