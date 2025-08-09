import re
import json

def chunk_text(txt, max_chars=2000, overlap=200):
    if not txt:
        return []
    txt = re.sub(r'\s+', ' ', txt).strip()
    chunks = []
    i = 0
    L = len(txt)
    while i < L:
        chunk = txt[i:i+max_chars]
        chunks.append(chunk.strip())
        i += max_chars - overlap
    return chunks

def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
