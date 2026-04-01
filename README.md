# RAG for PDF: Qdrant + LangChain + Gemini Embeddings

This project loads a local PDF, chunks it with LangChain, generates embeddings using Google Gemini, and stores them in a Qdrant vector database running in Docker.

## Prerequisites

- Python 3.10+ (recommended)
- Docker and Docker Compose
- Google Gemini API key

## Setup

1. **Clone / open the project**

   Make sure you are in the project root:

   ```bash
   cd RAG-1
   ```

2. **Create and activate a virtual environment (optional but recommended)**

   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # Windows
   ```

3. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables**

   Create a `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## Running Qdrant with Docker

The project uses Qdrant as the vector store. A Docker Compose file is provided.

1. **Start Qdrant**

   ```bash
   docker compose up -d
   ```

   This starts Qdrant on `http://localhost:6333` with a named Docker volume `qdrant_storage` so your data persists across restarts.

2. **Stop Qdrant**

   ```bash
   docker compose down
   ```

   The data remains in the `qdrant_storage` volume.

## Preparing the PDF

Place the PDF you want to index in the project root. By default, `rag.py` expects a file named `nodejs.pdf` in the same directory.

## Running the ingestion script

The main script is `rag.py`. It:

- Loads `nodejs.pdf` using `PyPDFLoader`.
- Splits the document into chunks with `RecursiveCharacterTextSplitter`.
- Generates embeddings with `GoogleGenerativeAIEmbeddings`.
- Stores the resulting vectors in a Qdrant collection named `learning_langchain`.

Run it with:

```bash
python rag.py
```

On success you should see:

```text
Injection Done
```

## Files

- `rag.py` – ingestion script that loads the PDF and pushes embeddings to Qdrant.
- `docker-compose.yml` – starts a Qdrant instance with a persistent volume.
- `requirements.txt` – Python dependencies.
- `nodejs.pdf` – example PDF to index.

## Notes

- Ensure Qdrant is running before executing `rag.py`, otherwise vector insertion will fail.
- If you change the PDF filename, update `pdf_path` in `rag.py` accordingly.
- To completely reset stored vectors, you can remove the `qdrant_storage` Docker volume:

  ```bash
  docker volume rm qdrant_storage
  ```
