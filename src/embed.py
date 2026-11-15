"""Embedding 封装：本地 BGE 中文小模型，零额外 API、CPU 可跑。

- 模型 BAAI/bge-small-zh-v1.5（约 95MB），首次运行会自动下载。
- BGE 系列用于检索时，query 侧要加指令前缀（见 QUERY_INSTRUCTION）。
"""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_documents(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def embed_query(text: str) -> list[float]:
    model = get_model()
    vec = model.encode(QUERY_INSTRUCTION + text, normalize_embeddings=True)
    return vec.tolist()
