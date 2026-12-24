# Lab Report Hybrid Search RAG — v0.1

## Architecture
PDF → PyMuPDF → chunking (300 words, 50 overlap)
→ BGE-small embeddings → Chroma (cosine)
→ Hybrid search (vector + BM25, alpha=0.6, min-max normalize)

## Results (10 questions, 2 chunks)
| System | Recall@5 |
|---|---|
| Vector-only | 1.000 |
| BM25-only | 1.000 |
| Hybrid | 1.000 |

**Note:** v0.1 me sirf 2 chunks hain — sab systems 100% recall dete hain.
v0.2 me zyada documents (5–10 lab reports) se meaningful comparison hoga.

## Run
pip install -r requirements.txt
python -m src.ingest
python -m src.embed
python -m src.search
python -m src.eval

## Tech Stack
- PyMuPDF (PDF extraction)
- sentence-transformers (BGE-small)
- ChromaDB (vector DB)
- rank-bm25 (keyword search)