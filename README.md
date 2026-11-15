# campus-rag —— 求职/校招知识库 RAG + 评测

一个「RAG 知识库 + 自建评测 harness」项目，用来证明两个差异化专长：

- **上下文工程**：分块、向量检索、知识库、上下文组织
- **LLM 评估**：指标体系、LLM-as-judge、回归检测

求职定位：福州 AI 应用开发工程师（大模型/AI 应用），差异化专长 = 上下文工程 + LLM 评估。

## 目录结构

```
campus-rag/
├── run.py               # 统一入口
├── requirements.txt
├── .env.example         # 复制为 .env 填 key
├── data/
│   ├── raw/             # 原始语料（.md/.txt）
│   └── gold/            # M2 评测集（golden QA）
└── src/
    ├── config.py        # 配置
    ├── chunking.py      # 分块
    ├── embed.py         # embedding（本地 BGE 中文小模型）
    ├── ingest.py        # 分块+向量化+入库
    └── rag.py           # 检索 + DeepSeek 生成
```

## 快速开始

```bash
# 1. 装依赖（建议先建虚拟环境）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. 配 key
copy .env.example .env        # 然后编辑 .env，填 DEEPSEEK_API_KEY

# 3. 入库（首次会下载 embedding 模型，约 95MB）
python run.py ingest

# 4. 提问
python run.py ask "福州有哪些 AI 应用开发公司？"
```

## 技术栈

| 层 | 选择 | 说明 |
|---|---|---|
| 生成 | DeepSeek API（deepseek-chat） | OpenAI 兼容，便宜 |
| Embedding | BAAI/bge-small-zh-v1.5（本地） | 中文好、CPU 可跑、零额外 API |
| 向量库 | Chroma（本地持久化） | 上手最快 |
| 分块 | 朴素字符窗口（500 字符 / 80 重叠） | M3 再考虑递归/语义分块 |

## 里程碑

- **M1（本周）**：RAG MVP 跑通 ✅ 脚手架已建，等你配 key + 放语料
- **M2（下周）**：评测 harness —— golden QA 30~50 条，5 个指标（hit@k / faithfulness / 相关性 / 延迟 / 成本），出第一份报告
- **M3（第 3-4 周）**：按评测找弱点 → 改进（重排、更优分块、prompt 调优）→ 复测，产出 before→after 对比表；加 Streamlit demo + 录演示动图，写进简历

## 简历上的叙事（先埋着，M3 再写）

> 独立搭建求职知识库 RAG 系统，并自建评测 harness 量化质量：检索 hit@k 从 X 提升到 Y，回答幻觉率从 A 降到 B（通过重排/分块优化/提示词工程）。
