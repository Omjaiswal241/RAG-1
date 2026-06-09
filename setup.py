"""
Initialization utilities for RAG system.
Includes setup functions for the vector store.
"""

from document_processor import DocumentProcessor
from data_retriever import DataRetriever
from langchain_qdrant import QdrantVectorStore
from config import GEMINI_API_KEY, EMBEDDING_MODEL, QDRANT_URL, COLLECTION_NAME


def initialize_vector_store(force_reinit: bool = False) -> None:
    """
    Initialize or reinitialize the vector store with document chunks.
    
    Args:
        force_reinit: If True, recreate the collection even if it exists
    """
    print("Processing documents...")
    processor = DocumentProcessor()
    split_docs = processor.process()
    print(f"✓ Loaded and split documents into {len(split_docs)} chunks")
    
    # Initialize embeddings
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY
    )
    
    print("Creating vector store...")
    vector_store = QdrantVectorStore.from_documents(
        documents=split_docs,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        force_recreate=force_reinit,
    )
    print(f"✓ Vector store initialized with collection: {COLLECTION_NAME}")
    

def verify_setup() -> bool:
    """
    Verify that all components are properly set up.
    
    Returns:
        True if setup is valid, False otherwise
    """
    try:
        print("Verifying setup...")
        
        # Check configuration
        from config import GEMINI_API_KEY, PDF_PATH
        if not GEMINI_API_KEY:
            print("✗ GEMINI_API_KEY not set")
            return False
        
        if not PDF_PATH.exists():
            print(f"✗ PDF file not found at {PDF_PATH}")
            return False
        
        print("✓ Configuration valid")
        
        # Check vector store connection
        retriever = DataRetriever()
        print("✓ Vector store connection successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Setup verification failed: {e}")
        return False


if __name__ == "__main__":
    print("RAG System Setup\n")
    
    if not verify_setup():
        print("\nRunning initialization...")
        initialize_vector_store()
        print("\nSetup complete!")
    else:
        print("System is ready to use!")
