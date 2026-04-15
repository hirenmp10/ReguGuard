# rag/chunker.py

import re

def split_into_articles(text):
    # Try to detect articles
    pattern = r'(Article\s*\d+.*?)((?=Article\s*\d+)|$)'
    
    matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)

    chunks = []

    # ✅ CASE 1: Article-based works
    if len(matches) > 5:
        for i, match in enumerate(matches):
            chunks.append({
                "article": f"Article {i+1}",
                "text": (match[0] + match[1]).strip()
            })
        return chunks

    # ❗ CASE 2: FALLBACK (guaranteed)
    print("⚠️ Article parsing failed → using fallback chunking")

    chunk_size = 800
    overlap = 100

    for i in range(0, len(text), chunk_size - overlap):
        chunk_text = text[i:i+chunk_size]

        chunks.append({
            "article": f"Chunk {i//(chunk_size - overlap)}",
            "text": chunk_text.strip()
        })

    return chunks