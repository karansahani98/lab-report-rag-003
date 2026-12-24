import pymupdf

def extract_text(pdf_path):
    doc = pymupdf.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text")
    return text
 
def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap
    return chunks

if __name__ == "__main__":
    text = extract_text("data/reports/patient_001_lab_report.pdf")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"\n--- CHUNK {i} ---")
        print(c[:300])