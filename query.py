"""Retrieve top-k chunks for a query and prepare an LLM prompt using Groq API.
Usage:
    python query.py --index_dir ./index_data --query "What were iPhone net sales?" --k 5
"""
import argparse, os, json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq

def load_index(index_dir):
    idx = faiss.read_index(os.path.join(index_dir, 'index.faiss'))
    with open(os.path.join(index_dir, 'metadata.json'), 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return idx, meta

def retrieve(query, idx, meta, model, k=5):
    qv = model.encode([query])
    qv = np.array(qv).astype('float32')
    faiss.normalize_L2(qv)
    D, I = idx.search(qv, k)
    results = []
    for i in I[0]:
        results.append(meta[i])
    return results

def make_prompt(query, retrieved):
    ctx = ''
    for r in retrieved:
        ctx += f"---\nSource: {r['id']} (page {r.get('page')}, type={r.get('type')})\n{r['text']}\n"
    instr = ("Answer the question using ONLY the above sources. If the answer is not present, reply: 'I don't know based on the document.' Cite sources like (page 5) or (table page-15).\n\n")
    prompt = instr + "CONTEXT:\n" + ctx + "\nQUESTION:\n" + query
    return prompt

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index_dir', required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--k', type=int, default=5)
    args = parser.parse_args()

    # Load index
    idx, meta = load_index(args.index_dir)
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Retrieve context
    retrieved = retrieve(args.query, idx, meta, model, k=args.k)
    prompt = make_prompt(args.query, retrieved)

    # Print retrieved prompt and sources
    print('\n=== Query TO LLM ===\n')
    print(args.query)  # limit output length
    print('\n=== SOURCES ===\n')
    for r in retrieved:
        print(f"- {r['id']} (page {r.get('page')}, type={r.get('type')})")

    # Groq API integration
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Please set your GROQ_API_KEY environment variable.")

    client = Groq(api_key=api_key)
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Use only the provided context."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    print("\n=== GROQ ANSWER ===\n")
    print(chat_completion.choices[0].message.content)
