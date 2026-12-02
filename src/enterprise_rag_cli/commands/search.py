from __future__ import annotations

import typer
from rich.panel import Panel
from rich.text import Text

from enterprise_rag_cli.application.retrieval import retrieve_chunks
from enterprise_rag_cli.config import get_settings
from enterprise_rag_cli.presentation import console
from enterprise_rag_cli.application.hybrid_retrieval import retrieve_hybrid_chunks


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