"""
Main RAG application module.
Orchestrates document processing, retrieval, and LLM interactions.
"""

import google.generativeai as genai
from config import GEMINI_API_KEY, LLM_MODEL, SYSTEM_PROMPT_TEMPLATE
from data_retriever import DataRetriever


def configure_gemini() -> None:
    """Configure Google Generative AI with API key."""
    genai.configure(api_key=GEMINI_API_KEY)


def get_llm_response(context: str, question: str) -> str:
    """
    Generate response from LLM using context and question.
    
    Args:
        context: Retrieved context from vector store
        question: User's question
        
    Returns:
        LLM generated response
    """
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )
    
    model = genai.GenerativeModel(LLM_MODEL)
    response = model.generate_content(prompt)
    return response.text


def main() -> None:
    """Main application flow."""
    # Configure Gemini
    configure_gemini()
    
    # Initialize retriever
    retriever = DataRetriever()
    
    # Get user query
    query = input("Ask your question: ")
    
    # Retrieve relevant context
    context = retriever.search_and_format(query=query)
    
    # Get LLM response
    response = get_llm_response(context=context, question=query)
    
    # Display answer
    print("\nAnswer:\n")
    print(response)


if __name__ == "__main__":
    main()
