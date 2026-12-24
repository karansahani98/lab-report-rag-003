import chromadb
from sentence_transformers import SentenceTransformer
from src.ingest import extract_text, chunk_text

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="lab_reports",
    metadata={"hnsw:space": "cosine"}
)

text = extract_text("data/reports/patient_001_lab_report.pdf")
chunks = chunk_text(text)

embeddings = model.encode(chunks, normalize_embeddings=True).tolist()

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings,
    documents=chunks,
    metadatas=[{"patient_id": "PAT-001", "document_type": "lab_report"} for _ in chunks]
)

print(f"Added {len(chunks)} chunks to Chroma")
print(f"Collection count: {collection.count()}") 