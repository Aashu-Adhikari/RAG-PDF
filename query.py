import argparse, os, json, numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from llama_cpp import Llama

def load_index(index_dir):
    idx = faiss.read_index(os.path.join(index_dir, 'index.faiss'))
    meta = json.load(open(os.path.join(index_dir, 'metadata.json'), 'r', encoding='utf-8'))
    return idx, meta

def retrieve(query, idx, meta, embed_model, k=5):
    qv = np.array(embed_model.encode([query])).astype('float32')
    faiss.normalize_L2(qv)
    _, I = idx.search(qv, k)
    return [meta[i] for i in I[0]]

def make_prompt(query, docs):
    context = ""
    for d in docs:
        context += f"---\nSource: {d['id']} (page {d['page']}, type={d['type']})\n{d['text']}\n"
    return (f"Use only the above context to answer the question. "
            f"If not found, reply: 'I don't know based on the document.'\n\n"
            f"{context}\nQuestion: {query}\nAnswer:")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index_dir', required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--k', type=int, default=2)
    args = parser.parse_args()

    idx, meta = load_index(args.index_dir)
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    docs = retrieve(args.query, idx, meta, embed_model, k=args.k)
    prompt = make_prompt(args.query, docs)

    llm = Llama(model_path=args.model_path, n_ctx=2048, n_threads=8, verbose=False)
    output = llm(prompt, max_tokens=512, temperature=0.0, stop=["</s>"])

    print("\n=== ANSWER ===\n")
    print(output["choices"][0]["text"])

    print("\n=== SOURCES ===")
    for d in docs:
        print(f"- {d['id']} (page {d['page']}, type={d['type']})")
