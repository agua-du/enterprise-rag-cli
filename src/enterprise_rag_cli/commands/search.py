from __future__ import annotations

import typer
from rich.panel import Panel
from rich.text import Text
from rich.table import Table

from enterprise_rag_cli.application.retrieval import retrieve_chunks
from enterprise_rag_cli.config import get_settings
from enterprise_rag_cli.presentation import console
from enterprise_rag_cli.application.hybrid_retrieval import retrieve_hybrid_chunks
from enterprise_rag_cli.application.reranked_retrieval import retrieve_reranked_chunks

app = typer.Typer(help="查看检索结果", no_args_is_help=True)


@app.command("dense")
def dense(
    question: str = typer.Argument(..., help="需要检索的问题"),
    top_k: int = typer.Option(5, "--top-k", min=1, max=20),
    ef: int | None = typer.Option(
        None, "--ef", min=1, max=32768,
        help="HNSW 搜索范围，默认读取配置",
    ),
) -> None:
    """使用问题向量查找相关片段。"""
    settings = get_settings()
    actual_ef = settings.hnsw_ef_search if ef is None else ef
    if actual_ef < top_k:
        raise typer.BadParameter("ef 不能小于 top-k")

    with console.status("正在检索相关片段…"):
        results = retrieve_chunks(question, settings, top_k, actual_ef)

    console.print(f"返回片段：{len(results)}；ef：{actual_ef}")
    for item in results:
        title = (
            f"第 {item.rank} 条 · 相似度 {item.score:.4f}"
            f" · {item.source_type}/{item.source_id}"
            f" · Chunk 位置 {item.position}"
        )
        console.print(Panel(Text(item.text), title=Text(title)))


@app.command("hybrid")
def hybrid(
    question: str = typer.Argument(..., help="需要检索的问题"),
    top_k: int = typer.Option(5, "--top-k", min=1, max=20),
    show_flow: bool = typer.Option(False, "--show-flow", help="显示两路候选配置"),
) -> None:
    """由 Milvus 完成两路检索与 RRF 融合。"""
    settings = get_settings()
    with console.status("正在进行混合检索…"):
        results = retrieve_hybrid_chunks(question, settings, top_k)
    if show_flow:
        console.print(
            f"向量候选最多 {settings.hybrid_dense_candidates} 个；"
            f"BM25 候选最多 {settings.hybrid_lexical_candidates} 个"
        )
        console.print(f"Milvus RRF：k={settings.rrf_k}；最终返回 {len(results)} 个片段")
    for item in results:
        title = (
            f"第 {item.rank} 条 · RRF {item.score:.6f}"
            f" · {item.source_type}/{item.source_id}"
            f" · Chunk 位置 {item.position}"
        )
        console.print(Panel(Text(item.text), title=Text(title)))


@app.command("rerank")
def rerank(
    question: str = typer.Argument(..., help="需要检索的问题"),
    top_k: int = typer.Option(5, "--top-k", min=1, max=20),
    show_flow: bool = typer.Option(False, "--show-flow"),
) -> None:
    """混合检索后，使用重排模型选择片段。"""
    settings = get_settings()
    with console.status("正在检索并重排片段…"):
        results = retrieve_reranked_chunks(question, settings, top_k)
    if show_flow:
        console.print(
            f"两路候选上限：向量 {settings.hybrid_dense_candidates}，"
            f"BM25 {settings.hybrid_lexical_candidates}"
        )
        console.print(
            f"RRF 后最多取 {settings.rerank_candidates} 个片段重排；"
            f"模型：{settings.rerank_model}；最终返回 {len(results)} 个"
        )

    table = Table(title="最终片段的排名变化")
    for name in ("RRF 排名", "最终排名", "重排分数", "文档来源"):
        table.add_column(name)
    for item in results:
        table.add_row(
            str(item.retrieval_rank), str(item.rank), f"{item.rerank_score:.4f}",
            Text(f"{item.source_type}/{item.source_id}"),
        )
    console.print(table)
    for item in results:
        console.print(Panel(Text(item.text), title=f"第 {item.rank} 条"))