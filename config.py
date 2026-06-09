"""
Configuration file for RAG system.
Contains all constants, API keys, and settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Model Configuration
EMBEDDING_MODEL = "gemini-embedding-2-preview"
LLM_MODEL = "gemini-2.5-flash"

# Document Processing Configuration
PDF_PATH = Path(__file__).parent / "nodejs.pdf"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Vector Store Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "learning_langchain"

# System Prompt Template
SYSTEM_PROMPT_TEMPLATE = """
You are a helpful AI Assistant who answers only from the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""
