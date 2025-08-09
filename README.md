# RAG Demo (Offline, Local LLM)

Retrieval-Augmented Generation (RAG) pipeline using:
- PyMuPDF & pdfplumber for PDF parsing
- sentence-transformers for embeddings
- FAISS for retrieval
- Local inference with LLM model (e.g., Mistral/LLaMA)

## Steps
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download a quantized model from HuggingFace and place in `./models/`.
   Example: https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF
3. Ingest PDF:
   ```bash
   python ingest.py --pdf "2022 Q3 AAPL.pdf" --out chunks.json
   ```
4. Build FAISS index:
   ```bash
   python index.py --chunks chunks.json --out_dir ./index_data
   ```
5. Query locally:
   ```bash
   python query.py --index_dir ./index_data --query "How much were iPhone net sales for the three months ended June 25, 2022?" --model_path ./models/mistral-7b-instruct-v0.2.Q4_K_M.gguf
   ```
