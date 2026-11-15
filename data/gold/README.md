# data/gold —— 评测集（M2）

放 golden QA 评测集，格式建议 `gold.jsonl`，每行一条：

```json
{"question": "问题", "answer": "标准答案要点", "sources": ["命中分块应包含的关键信息或来源文件名"]}
```

M2 会写 `src/eval_harness.py`，对这些题目跑 5 个指标：
1. 检索质量：Recall@k / hit@k、MRR
2. 生成忠实度：faithfulness（LLM-as-judge，答案是否只基于检索内容、无幻觉）
3. 回答相关性：是否答对 golden answer
4. 延迟：检索 + 生成耗时
5. 成本：每题的 token 消耗

先手工标注 30~50 条即可，足够做第一轮评测报告。
