from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.infrastructure.vector_store import (
    CHUNK_FIELDS,
    activate_chunk_collection,
    count_chunks,
    create_chunk_collection,
    create_milvus_client,
    resolve_collection,
)

# 写入 manifest，完整写完后再替换原文件。
def write_manifest(path: Path, manifest: dict) -> None:
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def _embedding_config(value: dict, path: Path) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Embedding 记录缺少有效的模型和维度：{path}")
    model = value.get("model")
    dimensions = value.get("dimensions")
    if (
        not isinstance(model, str) or not model.strip()
        or type(dimensions) is not int or dimensions <= 0
    ):
        raise ValueError(f"Embedding 记录缺少有效的模型和维度：{path}")
    return {"model": model, "dimensions": dimensions}


def _recover_embedding_config(path: Path, manifest: dict) -> dict:
    """从该任务的完整 Batch 请求中确认模型与维度。"""
    shards = manifest.get("shards", [])
    if not shards:
        raise ValueError(f"索引记录缺少 Embedding 配置，且没有可核对的 Batch 请求：{path}")
    recovered = None
    for shard in shards:
        requests_path = path.parent / "shards" / shard["shard_id"] / "requests.jsonl"
        if not requests_path.is_file():
            raise ValueError(f"无法确认索引的 Embedding 配置，找不到原 Batch 请求：{requests_path}")
        count = 0
        with requests_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                config = _embedding_config(json.loads(line).get("body"), requests_path)
                if recovered is not None and config != recovered:
                    raise ValueError(f"同一索引任务的 Batch 请求使用了不同的 Embedding 配置：{requests_path}")
                recovered = config
                count += 1
        if count == 0 or count != shard.get("requests"):
            raise ValueError(f"原 Batch 请求数量与任务记录不一致，无法确认 Embedding 配置：{requests_path}")
    return recovered


# 读取 manifest，必要时根据原 Batch 请求补齐模型记录。
def read_index_manifest(settings: Settings, collection: str) -> dict:
    for path in (settings.reports_dir / "index-jobs").glob("*/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("collection_name") != collection:
            continue
        if manifest.get("embedding") is None:
            manifest["embedding"] = _recover_embedding_config(path, manifest)
            write_manifest(path, manifest)
        _embedding_config(manifest["embedding"], path)
        return manifest
    raise ValueError(f"找不到索引记录：{collection}，请保留 reports/index-jobs")


def build_hybrid_index(settings: Settings) -> dict:
    client = create_milvus_client(settings)
    try:
        # 连接 Milvus，检查来源集合
        source = resolve_collection(client, settings.milvus_collection)
        source_record = read_index_manifest(settings, source)
        embedding = {
            "model": settings.embedding_model,
            "dimensions": settings.embedding_dimensions,
        }
        source_embedding = {
            "model": source_record["embedding"]["model"],
            "dimensions": source_record["embedding"]["dimensions"],
        }
        if source_embedding != embedding:
            raise ValueError(
                f"Embedding 配置不一致：来源索引为 {source_embedding}，"
                f"当前配置为 {embedding}"
            )
        client.load_collection(collection_name=source)
        expected = count_chunks(client, source)
        if expected == 0:
            raise ValueError("来源集合中没有可用的 Chunk")

        # 为本次构建创建新集合和记录
        run_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S") + "-" + uuid4().hex[:8]
        collection = f"{settings.milvus_collection}_{run_id.replace('-', '_')}"
        run_dir = settings.reports_dir / "index-jobs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "run_id": run_id,
            "collection_name": collection,
            "source_collection": source,
            "chunks": expected,
            "embedding": embedding,
            "chunk_policies": source_record["chunk_policies"],
            "lexical_analyzer": settings.lexical_analyzer,
            "completed": False,
        }
        path = run_dir / "manifest.json"
        write_manifest(path, manifest)
        create_chunk_collection(client, settings, collection)

        # 分批复制 Chunk 和向量
        fields = [*CHUNK_FIELDS, "vector"]
        iterator = client.query_iterator(
            collection_name=source, filter="", output_fields=fields,
            batch_size=settings.milvus_write_batch_size,
            consistency_level="Strong",
        )
        copied = 0
        try:
            while rows := iterator.next():
                batch = [{field: row[field] for field in fields} for row in rows]
                if any(len(row["vector"]) != settings.embedding_dimensions for row in batch):
                    raise RuntimeError("来源向量维度与配置不一致")
                result = client.insert(collection_name=collection, data=batch)
                if result["insert_count"] != len(batch):
                    raise RuntimeError("本批片段写入数量不完整")
                copied += len(batch)
        finally:
            iterator.close()

        # 验证新集合，切换业务入口
        client.flush(collection_name=collection)
        client.load_collection(collection_name=collection)
        if copied != expected or count_chunks(client, collection) != expected:
            raise RuntimeError("新集合的 Chunk 数量与来源不一致")
        manifest["completed"] = True
        write_manifest(path, manifest)
        activate_chunk_collection(client, collection, settings.milvus_collection)
        return manifest
    finally:
        client.close()