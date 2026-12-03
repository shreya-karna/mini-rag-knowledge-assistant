# Mini RAG Knowledge Assistant

A lightweight, local retrieval assistant that searches a Markdown knowledge base and returns the most relevant evidence passages. Built as an approachable introduction to retrieval-augmented generation (RAG).

**This project implements retrieval, not LLM-generated answers.** It deliberately shows source excerpts so results can be checked against the original text.

## Features

- Load knowledge from a Markdown file
- Split content into paragraph-sized passages
- Rank passages with TF-IDF and cosine similarity
- Display relevance scores and source labels
- Interactive terminal mode or one-shot CLI questions
- No API key or hosted model required

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python app.py
```

Ask one question directly:

```bash
python app.py "What is retrieval-augmented generation?"
```

Choose another knowledge file:

```bash
python app.py --knowledge path/to/notes.md "What does this document explain?"
```

## Example questions

- What is retrieval-augmented generation?
- How do text embeddings help search?
- What does cosine similarity measure?
- How can retrieval quality be evaluated?

## How it works

1. **Load** — read the Markdown knowledge file.
2. **Chunk** — split it into non-empty paragraphs.
3. **Vectorize** — create TF-IDF vectors for passages and the question.
4. **Rank** — calculate cosine similarity and sort the passages.
5. **Show evidence** — display the top matching excerpts and their source.

TF-IDF is a lexical baseline. It is fast and easy to understand, but may miss semantically related passages that use different words. An embedding model is a natural next step.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
mini-rag-knowledge-assistant/
├── app.py
├── knowledge_base.md
├── requirements.txt
├── tests/
│   └── test_app.py
└── README.md
```

## Tech stack

Python · scikit-learn · TF-IDF · cosine similarity · unittest

## Roadmap

- [ ] Add semantic retrieval with sentence-transformer embeddings
- [ ] Support multiple Markdown and PDF files
- [ ] Add an optional LLM response layer with citations
- [ ] Evaluate retrieval using precision@k and recall@k

---
Created as a compact learning project for NLP and RAG fundamentals.
