# RAG-PDF-Chatbot : Qdrant + LangChain + Gemini Embeddings

A modular RAG (Retrieval-Augmented Generation) system that loads a local PDF, chunks it with LangChain, generates embeddings using Google Gemini, and stores them in a Qdrant vector database running in Docker.

## Project Architecture

```
rag-system/
├── config.py                 # Configuration and constants
├── document_processor.py     # PDF loading and chunking logic
├── data_retriever.py         # Vector store and retrieval logic
├── main.py                   # Main RAG application orchestration
├── setup.py                  # Setup and initialization utilities
├── rag.py                    # Entry point (backward compatible)
├── docker-compose.yml        # Qdrant service configuration
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Prerequisites

- Python 3.10+ (recommended)
- Docker and Docker Compose
- Google Gemini API key

## Quick Start

### 1. Clone / Open the Project

```bash
cd RAG-1
```

### 2. Create and Activate Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/macOS
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Start Qdrant Vector Store

```bash
docker compose up -d
```

This starts Qdrant on `http://localhost:6333` with persistent storage.

### 6. Setup Vector Store (First Time Only)

```bash
python setup.py
```

This will:
- Verify your setup
- Load and process your PDF
- Create embeddings
- Initialize the Qdrant collection

### 7. Run the RAG Application

```bash
python rag.py
```

Or directly use the main module:

```bash
python main.py
```

## Module Documentation

### `config.py`
Centralized configuration management:
- API keys and model names
- File paths and settings
- Vector store configuration
- Prompt templates

### `document_processor.py`
**Class: `DocumentProcessor`**
- `load_pdf()` - Load PDF documents
- `split_documents()` - Split docs into chunks
- `process()` - Complete load + split pipeline

Example:
```python
from document_processor import DocumentProcessor

processor = DocumentProcessor()
chunks = processor.process()
```

### `data_retriever.py`
**Class: `DataRetriever`**
- `retrieve_relevant_chunks()` - Search similar documents
- `get_context_text()` - Format documents as text
- `search_and_format()` - Combined search + formatting

Example:
```python
from data_retriever import DataRetriever

retriever = DataRetriever()
context = retriever.search_and_format("your question")
```

### `main.py`
Main application orchestration:
- `configure_gemini()` - Setup Gemini API
- `get_llm_response()` - Generate LLM responses
- `main()` - Main application flow

### `setup.py`
Initialization and verification utilities:
- `initialize_vector_store()` - Create/update vector store
- `verify_setup()` - Check system configuration

## Usage Examples

### Interactive Q&A Session

```bash
python rag.py
Ask your question: What is Node.js?
Answer:
[LLM generates answer based on PDF content]
```

### Programmatic Usage

```python
from data_retriever import DataRetriever
import google.generativeai as genai
from config import GEMINI_API_KEY, LLM_MODEL

genai.configure(api_key=GEMINI_API_KEY)
retriever = DataRetriever()

# Search for relevant information
context = retriever.search_and_format("Your question here")

# Generate response
model = genai.GenerativeModel(LLM_MODEL)
response = model.generate_content(context)
print(response.text)
```

## Customization

### Change PDF File

Edit `config.py`:
```python
PDF_PATH = Path(__file__).parent / "your-file.pdf"
```

### Adjust Chunk Settings

Edit `config.py`:
```python
CHUNK_SIZE = 2000      # Larger chunks
CHUNK_OVERLAP = 500    # More overlap
```

### Change Vector Store Collection

Edit `config.py`:
```python
COLLECTION_NAME = "your_collection_name"
```

## Common Commands

```bash
# Start services
docker compose up -d

# Stop services
docker compose down

# View logs
docker compose logs -f qdrant

# Reset vector store
docker volume rm qdrant_storage

# Reinitialize with new PDF
python setup.py
```

## Troubleshooting

**Vector store connection error:**
- Ensure Qdrant is running: `docker compose ps`
- Check Qdrant is accessible: `http://localhost:6333`

**API key error:**
- Verify `.env` file exists in project root
- Ensure `GEMINI_API_KEY` is set correctly

**PDF not found:**
- Check `nodejs.pdf` exists in project root
- Update `PDF_PATH` in `config.py` if filename differs

**Out of memory on chunking:**
- Reduce `CHUNK_SIZE` in `config.py`
- Process smaller PDFs first

## Notes

- Ensure Qdrant is running before executing any RAG application
- Vector store data persists across container restarts
- To completely reset vectors: `docker volume rm qdrant_storage`
- Each module can be imported and used independently for custom workflows

## License

This project is open source and available under the MIT License.
