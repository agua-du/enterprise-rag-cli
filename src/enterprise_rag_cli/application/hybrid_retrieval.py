from __future__ import annotations

from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.domain.models import RetrievalResult
from enterprise_rag_cli.infrastructure.embeddings import embed_query
from enterprise_rag_cli.infrastructure.vector_store import (
    create_milvus_client,
    require_hybrid_collection,
    resolve_collection,
    search_hybrid_chunks,
)

# BM25 + 向量检索
def retrieve_hybrid_chunks(
    question: str,
    settings: Settings,
    top_k: int = 5,
) -> list[RetrievalResult]:
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    if not 1 <= top_k <= min(settings.hybrid_dense_candidates, settings.hybrid_lexical_candidates):
        raise ValueError("最终 top_k 不能大于任一路的候选上限，且至少为 1")
    if settings.hnsw_ef_search < settings.hybrid_dense_candidates:
        raise ValueError("HNSW ef 不能小于向量候选数量")

    client = create_milvus_client(settings)
    try:
        collection = resolve_collection(client, settings.milvus_collection)
        require_hybrid_collection(client, collection)
        client.load_collection(collection_name=collection)
        vector = embed_query(question, settings)
        return search_hybrid_chunks(client, collection, question, vector, top_k, settings)
    finally:
        client.close()
