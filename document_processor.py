"""
Document processor module.
Handles loading and splitting PDF documents into chunks.
"""

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP


class DocumentProcessor:
    """Handles PDF loading and document splitting."""
    
    def __init__(self, pdf_path: Path = PDF_PATH, chunk_size: int = CHUNK_SIZE, 
                 chunk_overlap: int = CHUNK_OVERLAP):
        """
        Initialize the document processor.
        
        Args:
            pdf_path: Path to the PDF file
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
    
    def load_pdf(self) -> list[Document]:
        """
        Load PDF document.
        
        Returns:
            List of documents from the PDF
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
        """
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found at {self.pdf_path}")
        
        loader = PyPDFLoader(file_path=self.pdf_path)
        documents = loader.load()
        return documents
    
    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of documents to split
            
        Returns:
            List of split document chunks
        """
        split_docs = self.text_splitter.split_documents(documents=documents)
        return split_docs
    
    def process(self) -> list[Document]:
        """
        Load and split PDF in one step.
        
        Returns:
            List of split document chunks
        """
        documents = self.load_pdf()
        split_docs = self.split_documents(documents)
        return split_docs
