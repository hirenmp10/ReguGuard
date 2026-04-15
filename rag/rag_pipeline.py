# rag/rag_pipeline.py

from rag.loader import load_pdf
from rag.cleaner import clean_text
from rag.chunker import split_into_articles
from rag.embedder import embed_chunks, model
from rag.vector_store import create_index
from rag.retriever import retrieve

import os
import faiss
import numpy as np
import pickle

INDEX_PATH = "data/faiss_index.bin"
CHUNKS_PATH = "data/chunks.pkl"

# -------- LOAD OR BUILD -------- #

def initialize_rag():
    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        print("✅ Loading existing index...")
        index = faiss.read_index(INDEX_PATH)

        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)

    else:
        print("⚙️ Building index (first time only)...")

        text = load_pdf("data/eu_ai_act.pdf")
        print("TEXT LENGTH:", len(text)) 
        text = clean_text(text)
        chunks = split_into_articles(text)
        print("chunks:", len(chunks))

        embeddings = embed_chunks(chunks)
        index = create_index(embeddings)

        # Save
        faiss.write_index(index, INDEX_PATH)
        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump(chunks, f)

    return index, chunks


# -------- INITIALIZE -------- #

index, chunks = initialize_rag()


# -------- FINAL FUNCTION -------- #

def run_rag(system_description):
    laws = retrieve(system_description, model, index, chunks)

    formatted = []

    for law in laws:
        formatted.append({
            "id": law["article"],  # Chunk / Article
            "summary": law["text"][:250].replace("\n", " "),
        })

    return {
        "laws": formatted
    }
def summarize(text):
    sentences = text.split(".")
    return ". ".join(sentences[:2]) + "."