def retrieve(query, model, index, chunks, k=5):
    query_embedding = model.encode([query])

    distances, indices = index.search(query_embedding, k*2)

    results = [chunks[i] for i in indices[0]]

    # 🔥 Keyword boost
    keywords = query.lower().split()

    scored = []
    for chunk in results:
        text = chunk["text"].lower()
        score = sum(word in text for word in keywords)
        scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])

    return [x[1] for x in scored[:k]]