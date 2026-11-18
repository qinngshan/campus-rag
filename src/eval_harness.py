# -*- coding: utf-8 -*-
"""M2 评测 harness：对 golden QA 跑 5 个指标，输出第一份评测报告。

指标：
1. hit@k / MRR —— 检索质量：top-k 分块是否命中标准关键事实
2. faithfulness —— 生成忠实度：LLM-as-judge 判断是否只基于资料、无幻觉
3. relevance —— 回答相关性：LLM-as-judge 判断是否答对标准答案
4. latency —— 延迟：检索 + 生成耗时（秒）
5. cost —— 成本：每题的 token 消耗（按 DeepSeek 价格折算）
"""
import json
import time
from pathlib import Path

from openai import OpenAI

from src.config import (
    DATA_GOLD,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    TOP_K,
)
from src.rag import retrieve, SYSTEM_PROMPT

# DeepSeek deepseek-chat 价格（元/百万 token，近似，2026 官网价）
PRICE_IN = 1.0
PRICE_OUT = 2.0


def load_gold() -> list[dict]:
    gold_path = DATA_GOLD / "gold.jsonl"
    items = []
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def hit_at_k(hits, gold_sources, k) -> bool:
    """检索 top-k 的 chunk 拼接文本，是否命中标准关键事实词（任意一个）。"""
    texts = " ".join(d for d, _, _ in hits[:k])
    return any(s in texts for s in gold_sources)


def mrr(hits, gold_sources) -> float:
    """第一个命中的位置倒数；未命中返回 0。"""
    for i, (d, _, _) in enumerate(hits):
        if any(s in d for s in gold_sources):
            return 1.0 / (i + 1)
    return 0.0


def generate(client: OpenAI, query: str, hits) -> tuple[str, dict]:
    """生成回答，返回 (answer, usage)。"""
    context = "\n\n".join(f"[来源 {m['source']}]\n{d}" for d, m, _ in hits)
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{query}"},
        ],
        temperature=0.2,
    )
    usage = dict(resp.usage) if resp.usage else {}
    return resp.choices[0].message.content, usage


def llm_judge(client: OpenAI, prompt: str) -> bool:
    """让大模型当裁判，输出 1/0 判断。"""
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=10,
    )
    text = resp.choices[0].message.content.strip().lower()
    return text.startswith("1") or "是" in text or "yes" in text or "忠实" in text or "正确" in text or "相关" in text


def judge_faithfulness(client: OpenAI, question: str, answer: str, hits) -> bool:
    context = "\n".join(d for d, _, _ in hits)
    prompt = (
        "你是一名严格的评估裁判。判断下面的【回答】是否忠实于【资料】、"
        "有没有编造资料里没有的内容。只输出一个数字：1=忠实无编造，0=有编造或答非所问。\n\n"
        f"【资料】\n{context[:1500]}\n\n【问题】\n{question}\n\n【回答】\n{answer}"
    )
    return llm_judge(client, prompt)


def judge_relevance(client: OpenAI, question: str, answer: str, gold_answer: str) -> bool:
    prompt = (
        "你是一名评估裁判。判断下面的【回答】是否回答了【问题】、"
        "关键信息是否和【标准答案】一致。只输出一个数字：1=答对，0=没答对。\n\n"
        f"【问题】\n{question}\n\n【标准答案】\n{gold_answer}\n\n【回答】\n{answer}"
    )
    return llm_judge(client, prompt)


def main() -> None:
    gold = load_gold()
    if not gold:
        print("[!] data/gold/gold.jsonl 为空，请先放评测集")
        return
    if not DEEPSEEK_API_KEY:
        print("[!] 缺少 DEEPSEEK_API_KEY，请配置 .env")
        return

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    rows = []
    total_tokens_in = total_tokens_out = 0

    for i, item in enumerate(gold, 1):
        q = item["question"]
        t0 = time.time()
        hits = retrieve(q, TOP_K)
        ans, usage = generate(client, q, hits)
        latency = time.time() - t0

        hit = hit_at_k(hits, item["sources"], TOP_K)
        mr = mrr(hits, item["sources"])
        faithful = judge_faithfulness(client, q, ans, hits)
        relevant = judge_relevance(client, q, ans, item["answer"])

        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        total_tokens_in += pt
        total_tokens_out += ct
        cost = (pt / 1e6) * PRICE_IN + (ct / 1e6) * PRICE_OUT

        rows.append(dict(question=q, hit=hit, mrr=round(mr, 3), faithful=faithful,
                         relevant=relevant, latency=round(latency, 2), cost=round(cost, 5)))
        print(f"[{i}/{len(gold)}] hit={hit} mrr={mr:.2f} 忠实={faithful} 相关={relevant} "
              f"延迟={latency:.2f}s 成本=¥{cost:.5f}  ← {q[:28]}")

    n = len(rows)
    hit_rate = sum(r["hit"] for r in rows) / n
    mrr_avg = sum(r["mrr"] for r in rows) / n
    faith_rate = sum(r["faithful"] for r in rows) / n
    relev_rate = sum(r["relevant"] for r in rows) / n
    latency_avg = sum(r["latency"] for r in rows) / n
    cost_total = (total_tokens_in / 1e6) * PRICE_IN + (total_tokens_out / 1e6) * PRICE_OUT

    report = {
        "n": n,
        "hit@k": round(hit_rate, 3),
        "mrr": round(mrr_avg, 3),
        "faithfulness": round(faith_rate, 3),
        "relevance": round(relev_rate, 3),
        "latency_avg_s": round(latency_avg, 2),
        "cost_total_yuan": round(cost_total, 4),
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "rows": rows,
    }
    out_path = DATA_GOLD / "report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 50)
    print("评测报告（M2 第一轮）")
    print("=" * 50)
    print(f"题目数      : {n}")
    print(f"hit@{TOP_K}     : {report['hit@k']:.1%}")
    print(f"MRR         : {report['mrr']:.3f}")
    print(f"faithfulness: {report['faithfulness']:.1%}")
    print(f"relevance   : {report['relevance']:.1%}")
    print(f"平均延迟    : {report['latency_avg_s']:.2f}s")
    print(f"总成本      : ¥{report['cost_total_yuan']:.4f}（in {total_tokens_in} / out {total_tokens_out} token）")
    print(f"\n报告已保存：{out_path}")


if __name__ == "__main__":
    main()
