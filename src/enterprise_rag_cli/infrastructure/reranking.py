from __future__ import annotations

from http import HTTPStatus
from math import isfinite

import dashscope
from dashscope import TextReRank
from requests.exceptions import ConnectionError, Timeout
from tenacity import (
    retry, retry_if_exception_type,
    stop_after_attempt, wait_random_exponential,
)

from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.domain.models import RetrievalResult


class TemporaryRerankError(RuntimeError):
    """可在短暂等待后重试的重排错误。"""

# 重试
@retry(
    retry=retry_if_exception_type((TemporaryRerankError, ConnectionError, Timeout)),
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _call_rerank(question: str, texts: list[str], top_n: int, settings: Settings):
    response = TextReRank.call(
        api_key=settings.dashscope_api_key.get_secret_value().strip(),
        model=settings.rerank_model,
        query=question,
        documents=texts,
        top_n=top_n,
        return_documents=False,
    )
    if response.status_code == HTTPStatus.OK:
        return response

    message = (
        f"重排调用失败：{response.code} {response.message}"
        f"；request_id={response.request_id}"
    )
    temporary = response.status_code in {500, 502, 503, 504} or (
        response.status_code == HTTPStatus.TOO_MANY_REQUESTS
        and response.code in {
            "Throttling", "Throttling.RateQuota",
            "Throttling.BurstRate", "Throttling.Concurrency",
        }
    )
    if temporary:
        raise TemporaryRerankError(message)
    raise RuntimeError(message)

# 重排
def rerank_chunks(
    question: str,
    candidates: list[RetrievalResult],
    settings: Settings,
    top_k: int = 5,
) -> list[RetrievalResult]:
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    if not 1 <= top_k <= 20:
        raise ValueError("top_k 需要在 1 到 20 之间")
    if not candidates:
        return []
    if len(candidates) > 20:
        raise ValueError("本项目单次重排最多接收 20 个片段")
    if (
        settings.dashscope_api_key is None
        or not settings.dashscope_api_key.get_secret_value().strip()
    ):
        raise RuntimeError("请先配置 RAG_DASHSCOPE_API_KEY")

    dashscope.base_http_api_url = str(settings.dashscope_base_http_api_url).rstrip("/")
    count = min(top_k, len(candidates))
    response = _call_rerank(question, [item.text for item in candidates], count, settings)
    rows = response.output["results"]
    if len(rows) != count:
        raise RuntimeError("重排返回的片段数量与请求不一致")

    seen: set[int] = set()
    for row in rows:
        index = row["index"]
        score = float(row["relevance_score"])
        if type(index) is not int or not 0 <= index < len(candidates) or index in seen:
            raise RuntimeError("重排返回的 index 越界或重复")
        if not isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("重排返回的分数无效")
        seen.add(index)

    rows = sorted(rows, key=lambda row: (-float(row["relevance_score"]), row["index"]))
    return [
        candidates[row["index"]].model_copy(update={
            "rank": rank,
            "retrieval_rank": candidates[row["index"]].rank,
            "rerank_score": float(row["relevance_score"]),
        })
        for rank, row in enumerate(rows, start=1)
    ]
