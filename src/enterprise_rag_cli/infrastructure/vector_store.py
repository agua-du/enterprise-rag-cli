from __future__ import annotations

from pymilvus import DataType, MilvusClient,Function, FunctionType,AnnSearchRequest, RRFRanker


from enterprise_rag_cli.config import Settings
from enterprise_rag_cli.domain.models import Chunk,RetrievalResult

# 创建milvus
def create_milvus_client(settings: Settings) -> MilvusClient:
    return MilvusClient(uri=settings.milvus_uri)

# 更新数据库
def upsert_chunks(
    client: MilvusClient,
    collection_name: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> None:
    rows = [
        {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "source_type": chunk.source_type,
            "source_id": chunk.source_id,
            "position": chunk.position,
            "text": chunk.text,
            "vector": vector,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=collection_name, data=rows)
    

# 创建一个新的集合
def create_chunk_collection(
    client: MilvusClient,
    settings: Settings,
    collection_name: str,
) -> None:
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=64,
    )
    schema.add_field(
        field_name="document_id",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(
        field_name="source_type",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(
        field_name="source_id",
        datatype=DataType.VARCHAR,
        max_length=128,
    )
    schema.add_field(
        field_name="position",
        datatype=DataType.INT64,
    )
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=8192,
        # 让正文参与 BM25 处理
        enable_analyzer=True,
        analyzer_params={"type": settings.lexical_analyzer},
    )
    # 存储向量，dim 是维度
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=settings.embedding_dimensions,
    )
    # 存储稀疏向量，供 BM25 检索使用
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    # BM25 检索函数
    schema.add_function(Function(
        name="chunk_bm25",
        input_field_names=["text"],
        output_field_names=["sparse_vector"],
        function_type=FunctionType.BM25,
    ))

    indexes = client.prepare_index_params()
    # Milvus 8.0.0 之后，向量索引和稀疏向量索引都需要单独创建。
    indexes.add_index(
        field_name="vector",
        # 使用HNSW索引，这里不过多解释，官方解释已经很清晰( https://milvus.io/docs/hnsw.md )
        index_type="HNSW",
        # metric_type="COSINE" 表示使用余献相似度衡量两个向量相似度
        metric_type="COSINE",
        # M是控制HNSW图构建的邻居连接规模
        # efConstruction是HNSW 建立索引时搜索候选邻居的范围
        params={"M": 16, "efConstruction": 200},
    )
    # BM25 检索索引
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
        params={
            "inverted_index_algo": "DAAT_MAXSCORE",
            "bm25_k1": 1.2,
            "bm25_b": 0.75,
        },
    )
    # 创建集合
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=indexes,
        # 一致性级别：Bounded 表示有界陈旧一致性，允许一定程度的数据可见性延迟
        consistency_level="Bounded",
    )

# 创建或切换别名
def activate_chunk_collection(
    client: MilvusClient,
    collection_name: str,
    alias: str,
) -> None:
    aliases = client.list_aliases()["aliases"]
    if alias in aliases:
        client.alter_alias(
            collection_name=collection_name,
            alias=alias,
        )
        return

    # 第一次迁移时，上一节创建的是同名实体 Collection。
    # 新版本已经完整写入后，才删除它并建立 Alias。
    if client.has_collection(collection_name=alias):
        client.drop_collection(collection_name=alias)
    client.create_alias(
        collection_name=collection_name,
        alias=alias,
    )

# Milvus寻找相识内容
def search_chunks(
    client: MilvusClient,
    collection_name: str,
    query_vector: list[float],
    top_k: int,
    ef: int = 64,
) -> list[RetrievalResult]:
    if not 1 <= top_k <= ef <= 32768:
        raise ValueError("参数需要满足 1 <= top_k <= ef <= 32768")

    search_results = client.search(
        collection_name=collection_name,
        # 检索向量字段
        anns_field="vector",
        # data 是数组，因为 Milvus 是支持一次检索多个查询向量
        data=[query_vector],
        # 最多返回条数
        limit=top_k,
        search_params={
            # 使用余弦相似度查找
            "metric_type": "COSINE",
            # HNSW搜索参数，ef 越大，搜索速度慢，召回率高，反之搜索快，召回率低
            "params": {"ef": ef},
        },
        # 查询返回结果的字段
        output_fields=[
            "document_id",
            "source_type",
            "source_id",
            "position",
            "text",
        ],
    )
    # 因为Milvus支持多条检索，而我们只检索一个查询向量，所以只取第 1 条
    hits = search_results[0]
    return [
        RetrievalResult(
            rank=rank,
            score=float(hit["distance"]),
            chunk_id=str(hit["chunk_id"]),
            document_id=str(hit["entity"]["document_id"]),
            source_type=str(hit["entity"]["source_type"]),
            source_id=str(hit["entity"]["source_id"]),
            position=int(hit["entity"]["position"]),
            text=str(hit["entity"]["text"]),
        )
        for rank, hit in enumerate(hits, start=1)
    ]

# 收集 Milvus 中的所有 source_id
def collect_index_document_ids(settings: Settings) -> tuple[str, set[str]]:
    client = create_milvus_client(settings)
    try:
        # 获取数据库中已存在的 Alias 名称列表
        aliases = client.list_aliases()["aliases"]
        if settings.milvus_collection not in aliases:
            raise RuntimeError("请先完成 Batch 全量索引构建并启用索引")

        # 查询 Alias 当前指向的Collection名称
        collection = client.describe_alias(
            alias=settings.milvus_collection,
        )["collection_name"]
        # 将查询所需数据和索引加载到查询节点
        client.load_collection(collection_name=collection)
        # 分批查询
        iterator = client.query_iterator(
            collection_name=collection,
            filter="",
            output_fields=["source_id"],
            batch_size=1000,
            consistency_level="Strong",
        )
        # 使用set去重
        document_ids: set[str] = set()
        try:
            while rows := iterator.next():
                document_ids.update(row["source_id"] for row in rows)
        finally:
            iterator.close()

        return collection, document_ids
    finally:
        client.close()


CHUNK_FIELDS = [
    "chunk_id", "document_id", "source_type", "source_id", "position", "text",
]


def resolve_collection(client: MilvusClient, name: str) -> str:
    """把查询入口解析为本次使用的实体集合。"""
    if name in client.list_aliases()["aliases"]:
        return client.describe_alias(alias=name)["collection_name"]
    if client.has_collection(collection_name=name):
        return name
    raise ValueError(f"找不到集合或别名：{name}")

# 查询实际片段数量
def count_chunks(client: MilvusClient, collection: str) -> int:
    rows = client.query(
        collection_name=collection, filter="", output_fields=["count(*)"],
        consistency_level="Strong",
    )
    return int(rows[0]["count(*)"])

# 用于检查目标集合是否包含两路检索需要的字段
def require_hybrid_collection(client: MilvusClient, collection: str) -> None:
    fields = {
        field["name"]
        for field in client.describe_collection(collection_name=collection)["fields"]
    }
    if not {"text", "vector", "sparse_vector"} <= fields:
        raise ValueError("集合缺少混合检索字段，请先执行 rag index hybrid-build")

# BM25 + 向量检索
def search_hybrid_chunks(
    client: MilvusClient,
    collection: str,
    question: str,
    query_vector: list[float],
    top_k: int,
    settings: Settings,
) -> list[RetrievalResult]:
    requests = [
        AnnSearchRequest(
            data=[query_vector],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {"ef": settings.hnsw_ef_search}},
            limit=settings.hybrid_dense_candidates,
        ),
        AnnSearchRequest(
            data=[question],
            anns_field="sparse_vector",
            param={"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}},
            limit=settings.hybrid_lexical_candidates,
        ),
    ]
    result = client.hybrid_search(
        collection_name=collection,
        reqs=requests,
        ranker=RRFRanker(k=settings.rrf_k),
        limit=top_k,
        output_fields=CHUNK_FIELDS,
        consistency_level="Strong",
    )
    return [
        RetrievalResult(
            rank=rank,
            score=float(hit["distance"]),
            chunk_id=str(hit["chunk_id"]),
            document_id=str(hit["entity"]["document_id"]),
            source_type=str(hit["entity"]["source_type"]),
            source_id=str(hit["entity"]["source_id"]),
            position=int(hit["entity"]["position"]),
            text=str(hit["entity"]["text"]),
        )
        for rank, hit in enumerate(result[0], start=1)
    ]