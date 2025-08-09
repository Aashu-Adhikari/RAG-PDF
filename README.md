# RAG Demo (Groq-ready) — For ML Engineer (1-2 years)

This repository contains a minimal Retrieval-Augmented Generation (RAG) demo that:
- ingests a PDF (text, tables, figures),
- chunks content and saves metadata,
- builds an embeddings index (FAISS) using sentence-transformers,
- answers queries by retrieving top-k chunks and calling Groq LLM using the Groq Python SDK.

## Files
- ingest.py  : Parse PDF and create chunked JSON (pages, tables, figures).
- index.py   : Build FAISS index from chunks (creates index.faiss and metadata.json).
- query.py   : Retrieve top-k chunks for a query and call Groq to generate an answer.
- utils.py   : Helper functions for chunking & serialization.
- requirements.txt : Python libs to install.
- RAG_Assessment_Methods_and_Reasoning.pdf : Methods & reasoning PDF included.

## Quick usage
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run ingestion:
   ```
   python ingest.py --pdf "2022 Q3 AAPL.pdf" --out chunks.json
   ```
3. Build index:
   ```
   python index.py --chunks chunks.json --out_dir ./index_data
   ```
4. Query with Groq:
   ```
   export GROQ_API_KEY='your_key_here'
   python query.py --index_dir ./index_data --query "How much were iPhone net sales for the three months ended June 25, 2022?"
   ```

## Notes
- The Groq call in `query.py` uses the `groq` Python SDK. Make sure your API key has chat/completions access.
- This is a simple, explainable demo suitable for assessment purposes. For production, add persistence, tests, error handling.
