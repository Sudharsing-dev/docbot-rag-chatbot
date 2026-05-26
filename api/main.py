# api/main.py

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path

# Add rag/ folder to path so we can import from it
sys.path.append(str(Path(__file__).parent.parent / "rag"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from generator import generate_answer

# Initialize FastAPI app
app = FastAPI(
    title="DocBot - RAG Chatbot API",
    description="Ask questions about Aerele Technologies",
    version="1.0.0"
)

# Define request body structure
class QuestionRequest(BaseModel):
    question: str

# Define response body structure
class AnswerResponse(BaseModel):
    question: str
    answer: str
    status: str


# ─────────────────────────────────────────
# Endpoint 1: Health Check
# ─────────────────────────────────────────
@app.get("/health")
def health_check():
    """Check if the API is running"""
    return {
        "status": "running",
        "message": "DocBot RAG API is up!"
    }


# ─────────────────────────────────────────
# Endpoint 2: Ask a Question
# ─────────────────────────────────────────
@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    Send a question and get an answer from the RAG pipeline.
    
    Example request body:
    {
        "question": "Where is Aerele located?"
    }
    """

    # Validate question is not empty
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty!"
        )

    try:
        # Call RAG pipeline
        answer = generate_answer(request.question)

        return AnswerResponse(
            question=request.question,
            answer=answer,
            status="success"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}"
        )


# ─────────────────────────────────────────
# Endpoint 3: Welcome Message
# ─────────────────────────────────────────
@app.get("/")
def root():
    """Welcome message"""
    return {
        "message": "Welcome to DocBot RAG API!",
        "endpoints": {
            "health": "GET /health",
            "ask": "POST /ask",
            "docs": "GET /docs"
        }
    }