import argparse, os, json, numpy as np
from sentence_transformers import SentenceTransformer
import faiss

def build_index(chunks_path, out_dir, model_name='all-MiniLM-L6-v2'):
    os.makedirs(out_dir, exist_ok=True)
    chunks = json.load(open(chunks_path, 'r', encoding='utf-8'))
    texts = [c['text'] for c in chunks]
    model = SentenceTransformer(model_name)
    embs = np.array(model.encode(texts, show_progress_bar=True)).astype('float32')
    faiss.normalize_L2(embs)
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    faiss.write_index(idx, os.path.join(out_dir, 'index.faiss'))
    json.dump(chunks, open(os.path.join(out_dir, 'metadata.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f"Index saved to {out_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunks', required=True)
    parser.add_argument('--out_dir', required=True)
    args = parser.parse_args()
    build_index(args.chunks, args.out_dir)
