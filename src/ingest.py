"""把 data/raw/ 下的 .md/.txt 语料：分块 -> 向量化 -> 写入 Chroma（幂等重建）。"""
import chromadb

from src.config import DATA_RAW, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from src.chunking import split_text
from src.embed import embed_documents

COLLECTION = "campus_rag"


def load_documents() -> list[dict]:
    docs = []
    for p in sorted(DATA_RAW.rglob("*")):
        if p.suffix.lower() not in {".md", ".txt"}:
            continue
        docs.append({"id": str(p.relative_to(DATA_RAW)), "text": p.read_text(encoding="utf-8")})
    return docs


def main() -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # 幂等：先删旧集合再重建（chromadb 不同版本接口略有差异，容错处理）
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    coll = client.create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}  # bge 向量已归一化，用余弦
    )

    docs = load_documents()
    if not docs:
        print("[!] data/raw/ 下没有 .md/.txt 文件，请先放语料")
        return

    ids, texts, metadatas = [], [], []
    for d in docs:
        for i, chunk in enumerate(split_text(d["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            ids.append(f"{d['id']}::chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": d["id"], "chunk": i})

    print(f"共 {len(texts)} 个分块，开始向量化（首次会下载 embedding 模型）…")
    embeddings = embed_documents(texts)

    coll.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    print(f"入库完成：{coll.count()} 条")


if __name__ == "__main__":
    main()
