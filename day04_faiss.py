import faiss


def search(model, passage_vectors, questions, query_prefix):
    # 每个向量在索引中的位置，对应它在 passages 中的原文位置。
    index = faiss.IndexFlatIP(passage_vectors.shape[1])
    index.add(passage_vectors)

    # questions 已经是列表。向量归一化后，内积就是余弦相似度。
    query_vectors = model.encode(
        questions, prompt=query_prefix, normalize_embeddings=True, show_progress_bar=False
    )
    return index.search(query_vectors, min(3, index.ntotal))
