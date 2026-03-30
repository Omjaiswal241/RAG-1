from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
import google.generativeai as genai
import os 
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

pdf_path = Path(__file__).parent / "nodejs.pdf"

loader = PyPDFLoader(file_path=pdf_path)
docs= loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

split_docs=text_splitter.split_documents(documents=docs)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=GEMINI_API_KEY
)

# vector_store = QdrantVectorStore.from_documents(
#     documents=[],
#     url="http://localhost:6333",
#     collection_name="learning_langchain",
#     embedding=embeddings
# )
# vector_store.add_documents(documents=split_docs)
# print("Injection Done")


retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain",
    embedding=embeddings
)

# Ask question
query = input("Ask your question: ")

# Search similar chunks
relevant_chunks = retriever.similarity_search(query=query)

# Convert to text
context_text = "\n\n".join([doc.page_content for doc in relevant_chunks])

# Prompt
SYSTEM_PROMPT = f"""
You are a helpful AI Assistant who answers only from the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context_text}

Question:
{query}
"""

# Gemini LLM
model = genai.GenerativeModel("gemini-2.5-flash")
response = model.generate_content(SYSTEM_PROMPT)

print("\nAnswer:\n")
print(response.text)