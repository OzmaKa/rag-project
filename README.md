# RAG Pipeline — Document Q&A

A document Q&A system built with Retrieval Augmented Generation (RAG).
Ask any question about a text document and get accurate, grounded answers.

## How it works

1. **Index** — splits the document into chunks, embeds each chunk using Cohere, stores vectors in ChromaDB
2. **Query** — embeds the question, finds the top 3 matching chunks, generates an answer using only the retrieved context

## Stack

- Python 3.12
- Cohere API — embeddings + generation
- ChromaDB — local vector database
- python-dotenv — environment variables

## Setup

1. Clone the repo
2. Install dependencies
    pip install chromadb cohere python-dotenv
3. Create a .env file
    COHERE_API_KEY=your_key_here
4. Add your document to documents/sample.txt

## Usage

Index your document first:
    python indexer.py

Then ask questions:
    python query.py
