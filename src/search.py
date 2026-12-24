import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("lab_reports")

all_data = collection.get()
documents = all_data["documents"]
ids = all_data["ids"]

tokenized = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized)

def normalize(scores):
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

def hybrid_search(query, alpha=0.6, top_k=3):
    q_emb = model.encode([query], normalize_embeddings=True).tolist()
    v_results = collection.query(query_embeddings=q_emb, n_results=len(documents))
    v_ids = v_results["ids"][0]
    v_scores = [1 - d for d in v_results["distances"][0]]

    b_scores = bm25.get_scores(query.lower().split())
    b_ids = ids

    v_norm = normalize(v_scores)
    b_norm = normalize(b_scores.tolist())

    scores = {}
    for i, cid in enumerate(v_ids):
        scores[cid] = alpha * v_norm[i]
    for i, cid in enumerate(b_ids):
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * b_norm[i]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return ranked

if __name__ == "__main__":
    query = "What is the HbA1c level?"
    results = hybrid_search(query)
    print(f"Query: {query}")
    for cid, score in results:
        print(f"  {cid}: {score:.3f}")