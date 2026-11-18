"""统一入口：在项目根目录运行。

用法：
  python run.py ingest          # 分块 + 向量化 + 入库
  python run.py ask "问题"      # RAG 提问（带引用来源）
"""
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]
    if cmd == "ingest":
        from src.ingest import main as ingest_main
        ingest_main()
    elif cmd == "ask":
        from src.rag import answer
        q = sys.argv[2] if len(sys.argv) > 2 else "福州有哪些 AI 应用开发公司？"
        try:
            ans, hits = answer(q)
        except RuntimeError as e:
            print(f"[!] {e}")
            return
        print("回答：", ans)
        print("\n引用来源：")
        for d, meta, dist in hits:
            print(f"  - {meta['source']} (余弦距离 {dist:.3f})")
    elif cmd == "eval":
        from src.eval_harness import main as eval_main
        eval_main()
    else:
        print(f"未知命令：{cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
