import json
from src.search import hybrid_search, collection, model, documents, ids, bm25, normalize

def vector_only_search(query, top_k=5):
    q_emb = model.encode([query], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=top_k)
    return results["ids"][0]

def bm25_only_search(query, top_k=5):
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [r[0] for r in ranked]

def recall_at_k(retrieved, relevant, k=5):
    retrieved_k = retrieved[:k]
    hits = sum(1 for r in relevant if r in retrieved_k)
    return hits / len(relevant) if relevant else 0

with open("data/eval/questions.json") as f:
    questions = json.load(f)

systems = {
    "vector_only": lambda q: vector_only_search(q),
    "bm25_only": lambda q: bm25_only_search(q),
    "hybrid": lambda q: [cid for cid, _ in hybrid_search(q, top_k=5)]
}

for name, fn in systems.items():
    recalls = []
    for item in questions:
        retrieved = fn(item["question"])
        recalls.append(recall_at_k(retrieved, item["relevant_chunks"]))
    avg = sum(recalls) / len(recalls)
    print(f"{name}: Recall@5 = {avg:.3f}")