import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_chunks(jsonl_path):
    chunks = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"⚠️ Skipping malformed JSON on line {line_num}")
    return chunks

def get_contextual_text(chunk):
    """Prepends Act name and Section/Para to the text for better retrieval."""
    meta = chunk["metadata"]
    
    # Clean source name
    source = meta.get("source", "")
    source = source.rsplit('.', 1)[0] # Strips .pdf, .PDF, etc.
    source = source.replace("_", " ")
    
    # Determine the correct label and number based on the metadata
    if "section" in meta:
        label = "Section"
        sec_num = meta["section"]
    elif "article" in meta:
        label = "Article"
        sec_num = meta["article"]
    elif "para" in meta:
        label = "Para"
        sec_num = meta["para"]
    else:
        label = ""
        sec_num = ""
        
    # Handle split parts (e.g., CG Rent Act Section 11 Part 2)
    part_str = f" (Part {meta['part']})" if "part" in meta else ""
    
    if sec_num:
        return f"[{source}] [{label} {sec_num}]{part_str} {chunk['text']}"
    return f"[{source}]{part_str} {chunk['text']}"

def main():
    chunks_file = PROJECT_ROOT / "data/processed/chunks_v2.jsonl"
    db_path = PROJECT_ROOT / "data/vector_db"
    collection_name = "legal_chunks"
    batch_size = 5000

    chunks = load_chunks(chunks_file)
    print(f"Loaded {len(chunks)} chunks.")

    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = [get_contextual_text(chunk) for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [chunk["metadata"] for chunk in chunks]

    print("Generating embeddings...")
    # normalize_embeddings=True ensures cosine distance works perfectly
    embeddings = model.encode(
        texts, 
        show_progress_bar=True, 
        batch_size=32,
        normalize_embeddings=True 
    )

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
        
    collection = client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    total = len(chunks)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        print(f"Adding batch {start} to {end-1}...")
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=texts[start:end],
            metadatas=metadatas[start:end]
        )

    print(f"✅ Stored {total} chunks in Chroma at {db_path}")

if __name__ == "__main__":
    main()