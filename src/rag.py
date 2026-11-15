"""RAG 主流程：检索 top-k 分块 -> 拼上下文 -> DeepSeek 生成回答。"""
import chromadb
from openai import OpenAI

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    CHROMA_DIR,
    TOP_K,
)
from src.embed import embed_query

COLLECTION = "campus_rag"
SYSTEM_PROMPT = (
    "你是求职助手，只根据【资料】回答，资料里没有的明确说不知道，绝不编造。"
    "回答简洁、给可执行信息，结尾附上依据的【来源】编号。"
)


def retrieve(query: str, top_k: int = TOP_K) -> list[tuple[str, dict, float]]:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    coll = client.get_collection(COLLECTION)
    q = embed_query(query)
    res = coll.query(query_embeddings=[q], n_results=top_k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0] if res.get("distances") else [0.0] * len(docs)
    return list(zip(docs, metas, dists))


def answer(query: str, top_k: int = TOP_K) -> tuple[str, list[tuple[str, dict, float]]]:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY：请把 .env.example 复制为 .env 并填 key")

    hits = retrieve(query, top_k)
    context = "\n\n".join(f"[来源 {m['source']}]\n{d}" for d, m, _ in hits)

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{query}"},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content, hits
