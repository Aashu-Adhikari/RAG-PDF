"""Build FAISS index from chunk JSON.
Usage:
    python index.py --chunks chunks.json --out_dir ./index_data
Produces:
    index_data/index.faiss
    index_data/metadata.json
"""
import argparse, os, json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

def build_index(chunks_path, out_dir, model_name='all-MiniLM-L6-v2'):
    os.makedirs(out_dir, exist_ok=True)
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    texts = [c['text'] for c in chunks]
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, show_progress_bar=True)
    embs = np.array(embs).astype('float32')
    # normalize for cosine similarity
    faiss.normalize_L2(embs)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    faiss.write_index(index, os.path.join(out_dir, 'index.faiss'))
    # save metadata
    with open(os.path.join(out_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Saved FAISS index and metadata to {out_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunks', required=True)
    parser.add_argument('--out_dir', required=True)
    args = parser.parse_args()
    build_index(args.chunks, args.out_dir)
