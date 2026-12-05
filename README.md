# Mini RAG Knowledge Assistant

This is a small project for exploring how retrieval-augmented generation works. It began with a simple TF-IDF search over a Markdown file. The newer version keeps that original command-line tool and adds a second workflow: upload documents, find relevant passages with embeddings, and ask a local language model to answer from those passages.

I kept the two approaches separate on purpose. TF-IDF is easier to inspect and makes a useful baseline; embeddings can find related ideas even when the wording is different. Neither approach is perfect, so the app shows the passages it retrieved instead of asking you to trust the generated answer blindly.

## What it can do

- Search the sample Markdown knowledge base from the terminal using TF-IDF.
- Upload text-based PDF files, TXT files, and Markdown files in the Streamlit app.
- Split uploaded text into overlapping chunks while keeping the filename and PDF page number.
- Create sentence embeddings with the all-MiniLM-L6-v2 model.
- Rank chunks using cosine similarity. The vector store normalizes vectors itself and rejects invalid values, so retrieval remains correct even if a caller supplies unnormalized embeddings.
- Send the retrieved chunks to a local Ollama model and ask it to answer with source labels.
- Expand the source section to check which passages were supplied to the model.
- Calculate Precision@K, Recall@K, and Mean Reciprocal Rank with the evaluation helpers.

## Why these tools?

**TF-IDF and embeddings serve different purposes.** The original CLI uses TF-IDF because it is lightweight and makes the retrieval steps easy to follow. The Streamlit workflow uses Sentence Transformers because semantic similarity is useful when a question and its answer use different words.

**The vector store is deliberately simple.** It keeps normalized vectors in memory and compares them with a matrix multiplication. It also checks embedding dimensions and finite values, and safely handles zero-length vectors. This is enough for a small demo and avoids adding a database before one is needed. It will not be a good fit for a very large collection.

**Ollama keeps answer generation local.** The app sends the retrieved text to the Ollama server running on the same machine. The default model is llama3.2:3b, but the sidebar accepts another model name if it has already been installed.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS or Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the original command-line version

```bash
python app.py
python app.py "What is retrieval-augmented generation?"
```

### Run the document chat app

1. Install Ollama from https://ollama.com/ and start it.
2. Download the default model with `ollama pull llama3.2:3b`.
3. Start the interface with `streamlit run streamlit_app.py`.
4. Upload one or more PDF, TXT, or Markdown files in the sidebar.
5. Choose **Process documents**, then ask a question in the chat box.

If Ollama is not running, the app will show a connection error when it tries to generate an answer. The embedding model is downloaded the first time it is needed.

## How a question is answered

1. The uploaded files are read and split into chunks.
2. Each chunk is converted into an embedding vector.
3. The question is embedded using the same model.
4. The vector store ranks chunks by cosine similarity and returns the top results.
5. The generator sends those passages and the question to Ollama.
6. The answer and retrieved passages are shown in the chat.

The source labels are instructions to the language model, not a guarantee that every citation is correct. Check the displayed passages when accuracy matters.

## Current limitations

- Scanned PDFs are not supported because OCR has not been added.
- The vector store is in memory. Uploads need to be processed again after the app session is lost.
- Chat history is kept in the Streamlit session, not saved to a database.
- The app retrieves text passages; it does not understand tables, charts, or images inside documents.
- A local model's answer quality depends on the model and the quality of the retrieved context.

These are deliberate limits of the current version, not features the project claims to have solved.

## Run the tests

```bash
pytest -q
```

The tests cover the original text search, chunk splitting, vector-store validation and cosine ranking, and the retrieval-metric helpers. They do not replace testing the full Streamlit and Ollama workflow on a machine with the required models installed.

## Project layout

```text
app.py                         Original TF-IDF CLI
streamlit_app.py               Document upload and chat interface
src/rag_assistant/
  models.py                    Document and retrieval data classes
  document_loader.py           PDF, TXT, and Markdown loading
  chunking.py                  Overlapping text chunks
  embeddings.py                Sentence Transformer wrapper
  vector_store.py              In-memory vector search
  retriever.py                 Question-to-passage retrieval
  generator.py                 Ollama request and answer prompt
  pipeline.py                  Connects the RAG steps
  evaluation.py                Retrieval metric helpers
tests/                         Unit tests
```

## Stack

Python, scikit-learn, NumPy, Sentence Transformers, Streamlit, pypdf, requests, and Ollama.
