from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_chunks(chunks):
    if len(chunks) == 0:
        raise ValueError("❌ No chunks found — chunking failed")

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)

    return embeddings