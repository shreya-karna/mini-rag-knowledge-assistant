# Mini Knowledge Base

## Retrieval-augmented generation

Retrieval-augmented generation, often called RAG, retrieves relevant information from an external knowledge source before a language model generates a response. Retrieval can ground responses in documents and make supporting evidence easier to trace.

## Text embeddings

An embedding is a numerical representation of text. Embedding models map text into vectors so related pieces of text can be compared in a vector space. Semantic retrieval commonly uses embeddings to find passages with similar meaning even when they do not share exact words.

## Vector search and cosine similarity

Vector search compares a query vector with stored document vectors. Cosine similarity is one common measure; it compares the angle between two vectors. A larger cosine similarity generally indicates that two vectors point in a more similar direction.

## TF-IDF retrieval

TF-IDF means term frequency-inverse document frequency. It represents text using weighted word features. Words frequent in one passage but less common across the collection receive more weight. TF-IDF is fast and simple, but it is lexical and can miss related passages that use different vocabulary.

## Evaluating retrieval

Retrieval quality can be evaluated with labelled questions and relevant passages. Precision at k measures how many of the top k retrieved passages are relevant. Recall at k measures how many known relevant passages appear in the top k results. Human review helps check whether retrieved evidence actually supports a question.

## Responsible use

A retrieval score is a ranking signal, not proof that a passage is correct. Users should inspect the source text and avoid treating similarity scores as confidence or truth probabilities.
