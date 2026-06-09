"""
Data retriever module.
Handles embeddings and vector store retrieval operations.
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from config import GEMINI_API_KEY, EMBEDDING_MODEL, QDRANT_URL, COLLECTION_NAME


class DataRetriever:
    """Handles vector store operations and document retrieval."""
    
    def __init__(self, api_key: str = GEMINI_API_KEY, 
                 embedding_model: str = EMBEDDING_MODEL,
                 qdrant_url: str = QDRANT_URL,
                 collection_name: str = COLLECTION_NAME):
        """
        Initialize the data retriever.
        
        Args:
            api_key: Google Generative AI API key
            embedding_model: Name of the embedding model
            qdrant_url: URL of the Qdrant vector store
            collection_name: Name of the collection in Qdrant
        """
        self.api_key = api_key
        self.embedding_model = embedding_model
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        
        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.embedding_model,
            google_api_key=self.api_key
        )
        
        # Initialize vector store
        self.vector_store = self._initialize_vector_store()
    
    def _initialize_vector_store(self) -> QdrantVectorStore:
        """
        Initialize connection to existing Qdrant collection.
        
        Returns:
            QdrantVectorStore instance
        """
        vector_store = QdrantVectorStore.from_existing_collection(
            url=self.qdrant_url,
            collection_name=self.collection_name,
            embedding=self.embeddings
        )
        return vector_store
    
    def retrieve_relevant_chunks(self, query: str, k: int = 4) -> list[Document]:
        """
        Search for documents similar to the query.
        
        Args:
            query: The search query
            k: Number of top results to return
            
        Returns:
            List of relevant document chunks
        """
        relevant_chunks = self.vector_store.similarity_search(query=query, k=k)
        return relevant_chunks
    
    def get_context_text(self, documents: list[Document]) -> str:
        """
        Convert documents to context text.
        
        Args:
            documents: List of document chunks
            
        Returns:
            Combined text from all documents
        """
        context_text = "\n\n".join([doc.page_content for doc in documents])
        return context_text
    
    def search_and_format(self, query: str, k: int = 4) -> str:
        """
        Search for relevant documents and format as context.
        
        Args:
            query: The search query
            k: Number of top results to return
            
        Returns:
            Formatted context text
        """
        relevant_chunks = self.retrieve_relevant_chunks(query=query, k=k)
        context_text = self.get_context_text(relevant_chunks)
        return context_text
