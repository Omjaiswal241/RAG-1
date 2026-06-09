"""
RAG-1: Qdrant + LangChain + Gemini Embeddings
A modular RAG system for document processing and retrieval.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .config import *
from .document_processor import DocumentProcessor
from .data_retriever import DataRetriever
from .main import main, get_llm_response, configure_gemini

__all__ = [
    "DocumentProcessor",
    "DataRetriever", 
    "main",
    "get_llm_response",
    "configure_gemini",
]
