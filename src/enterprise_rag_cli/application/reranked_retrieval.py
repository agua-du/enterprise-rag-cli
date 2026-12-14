from enterprise_rag_cli.application.hybrid_retrieval import retrieve_hybrid_chunks
from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.domain.models import RetrievalResult
from enterprise_rag_cli.infrastructure.reranking import rerank_chunks

# 重排检索
def retrieve_reranked_chunks(
    question: str,
    settings: Settings,
    top_k: int = 5,
) -> list[RetrievalResult]:
    if not 1 <= top_k <= settings.rerank_candidates:
        raise ValueError("最终 top_k 不能大于重排候选数量，且至少为 1")
    candidates = retrieve_hybrid_chunks(
        question, settings, top_k=settings.rerank_candidates,
    )
    return rerank_chunks(question, candidates, settings, top_k)