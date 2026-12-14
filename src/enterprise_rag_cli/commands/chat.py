from __future__ import annotations

from enum import Enum

import typer
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from enterprise_rag_cli.application.rag import answer_question
from enterprise_rag_cli.config import get_settings
from enterprise_rag_cli.presentation import console


class Retriever(str, Enum):
    dense = "dense"
    hybrid = "hybrid"


def chat(
    question: str = typer.Argument(..., help="要询问的问题"),
    top_k: int | None = typer.Option(None, "--top-k", min=1, max=20),
    retriever: Retriever | None = typer.Option(
        None, "--retriever", help="dense 为向量检索，hybrid 为混合检索",
    ),
    use_rerank: bool = typer.Option(False, "--rerank", help="对混合检索结果重排"),
) -> None:
    """根据当前文档库回答一个问题。"""
    settings = get_settings()
    mode = settings.retrieval_mode if retriever is None else retriever.value
    actual_top_k = settings.default_top_k if top_k is None else top_k
    with console.status("正在检索文档并生成答案…"):
        result = answer_question(question, settings, actual_top_k, mode, use_rerank=use_rerank)

    console.print(Panel(Markdown(result.answer), title="回答", border_style="green"))
    score_label = "重排分数" if use_rerank else (
        "RRF 分数" if mode == "hybrid" else "相似度"
    )

    table = Table(title="检索来源")
    for name in ("编号", score_label, "文档来源", "内容预览"):
        table.add_column(name)
    for item in result.evidence:
        score = item.rerank_score if use_rerank else item.score
        table.add_row(
            str(item.rank), f"{score:.6f}",
            Text(f"{item.source_type}/{item.source_id}"),
            Text(" ".join(item.text.split())[:120]),
        )
    console.print(table)
