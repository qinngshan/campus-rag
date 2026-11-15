"""全局配置：路径、API 参数、检索参数。"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"      # 原始语料（.md / .txt）
DATA_GOLD = ROOT / "data" / "gold"    # M2 评测集（golden QA）
CHROMA_DIR = ROOT / "chroma_db"       # 向量库本地存储

# DeepSeek（OpenAI 兼容）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 检索 / 分块参数
TOP_K = 5
CHUNK_SIZE = 500     # 每个分块的最大字符数
CHUNK_OVERLAP = 80   # 相邻分块重叠字符数
