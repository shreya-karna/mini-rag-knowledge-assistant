# Mini RAG Knowledge Assistant

A local-first Retrieval-Augmented Generation project. The original TF-IDF command-line search remains available, alongside semantic retrieval, PDF/TXT/Markdown ingestion, a Streamlit chat interface, source passages, and local answer generation with Ollama.

## Features

- Original TF-IDF + cosine similarity CLI (preserved in app.py)
- PDF (text-based), TXT, and Markdown document uploads
- Overlapping chunks with file and PDF page metadata
- Sentence Transformer embeddings using all-MiniLM-L6-v2
- In-memory vector similarity search
- Streamlit chat interface with follow-up conversation context
- Local LLM answers through Ollama (default: llama3.2:3b)
- Retrieved evidence shown with every answer
- Precision@K, Recall@K, and Mean Reciprocal Rank helpers
- Unit tests for the original CLI and new RAG components

Privacy: the embedding model is downloaded the first time it is used. Embedding and generation then run locally. Ollama is called at localhost. Documents and the vector index are kept in the app session; no hosted vector database is used. The index and chat history are not persisted after the session ends.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Original CLI

```bash
python app.py
python app.py "What is retrieval-augmented generation?"
```

### Streamlit + local LLM

1. Install and start Ollama: https://ollama.com/
2. Download a local model: `ollama pull llama3.2:3b`
3. Run: `streamlit run streamlit_app.py`
4. Upload PDF, TXT, or Markdown documents in the sidebar.
5. Select Process documents, then ask questions in the chat.

You can change the model name in the sidebar if another model is already installed in Ollama.

## Architecture

1. Load text and retain source/page metadata.
2. Split documents into overlapping chunks.
3. Embed chunks with Sentence Transformers.
4. Embed the question and retrieve the closest chunks.
5. Send the retrieved context to Ollama with instructions to answer only from evidence and cite source labels.
6. Display the answer and original passages for verification.

LLM citations can still be incorrect; check the displayed passages. Scanned/image-only PDFs need OCR, which is not included. The current vector index is in-memory, not a persistent FAISS/Chroma database.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Structure

```text
app.py
streamlit_app.py
src/rag_assistant/
  models.py
  document_loader.py
  chunking.py
  embeddings.py
  vector_store.py
  retriever.py
  generator.py
  pipeline.py
  evaluation.py
tests/
```

## Tech stack

Python · Streamlit · Sentence Transformers · NumPy · scikit-learn · Ollama · pypdf · unittest
