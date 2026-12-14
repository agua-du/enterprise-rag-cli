from __future__ import annotations

from typing import Literal

from enterprise_rag_cli.application.hybrid_retrieval import retrieve_hybrid_chunks
from enterprise_rag_cli.application.retrieval import retrieve_chunks
from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.domain.models import RagAnswer
from enterprise_rag_cli.infrastructure.generation import (
    generate_answer,
    render_answer_prompt,
)
from enterprise_rag_cli.application.reranked_retrieval import retrieve_reranked_chunks

# 回答问题
def answer_question(
    question: str,
    settings: Settings,
    top_k: int,
    retriever: Literal["dense", "hybrid"] | None = None,
    use_rerank: bool = False,
) -> RagAnswer:
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    mode = settings.retrieval_mode if retriever is None else retriever
    if use_rerank and mode != "hybrid":
        raise ValueError("本章重排需要使用 hybrid 检索")
    if use_rerank:
        evidence = retrieve_reranked_chunks(question, settings, top_k)
    elif mode == "hybrid":
        evidence = retrieve_hybrid_chunks(question, settings, top_k)
    elif mode == "dense":
        evidence = retrieve_chunks(question, settings, top_k)
    else:
        raise ValueError("retriever 只能是 dense 或 hybrid")
    if not evidence:
        raise RuntimeError("Milvus 没有返回可用的检索结果")

    prompt = render_answer_prompt(question, evidence)
    answer = generate_answer(prompt, settings)
    return RagAnswer(question=question, answer=answer, evidence=evidence)