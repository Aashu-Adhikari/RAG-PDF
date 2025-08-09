"""Ingest PDF and extract pages, tables, and figure captions.
Produces a JSON list of chunks with metadata.
Usage:
    python ingest.py --pdf "2022 Q3 AAPL.pdf" --out chunks.json
"""
import argparse, fitz, pdfplumber, pandas as pd
from utils import chunk_text, save_json

def ingest(pdf_path, out_path):
    chunks = []
    # extract full page text with PyMuPDF
    with fitz.open(pdf_path) as doc:
        for pno in range(len(doc)):
            page = doc[pno]
            text = page.get_text('text')
            # chunk page text
            for i, c in enumerate(chunk_text(text)):
                chunks.append({
                    'id': f'page-{pno+1}-chunk-{i+1}',
                    'page': pno+1,
                    'type': 'text',
                    'text': c
                })
            # capture a short candidate caption region (first 400 chars)
            caption = (text[:400] + '...') if text else ''
            if caption:
                chunks.append({
                    'id': f'figure-caption-{pno+1}',
                    'page': pno+1,
                    'type': 'figure',
                    'text': caption
                })
    # extract tables with pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            for ti, t in enumerate(tables):
                if not t or len(t) < 2:
                    continue
                df = pd.DataFrame(t[1:], columns=t[0])
                table_text = df.to_csv(index=False)
                chunks.append({
                    'id': f'table-{pno+1}-{ti+1}',
                    'page': pno+1,
                    'type': 'table',
                    'text': table_text
                })
    save_json(chunks, out_path)
    print(f"Saved {len(chunks)} chunks to {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', required=True, help='Path to PDF')
    parser.add_argument('--out', required=True, help='Output JSON path')
    args = parser.parse_args()
    ingest(args.pdf, args.out)
