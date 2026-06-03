import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(__file__)

# HuggingFace 缓存目录
os.environ["HF_HOME"] = os.path.join(BASE_DIR, "hf_cache")

# Embedding — 本地已下载，直接指路径，不走网络
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    os.path.join(BASE_DIR, "hf_cache", "BAAI", "bge-m3"),
)
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cuda")

# DeepSeek
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"

# ChromaDB
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", os.path.join(BASE_DIR, "chroma_db"))
CHROMA_COLLECTION_NAME = "fire_regulations"

# Chunking
CHUNK_SIZE = 512
CHUNK_OVERLAP = 100

# Retrieval
RETRIEVER_K = 5

# 自建知识库 (FAISS+BM25+Rerank) — 检索走 REST API，元数据读本地 chunks.json
CUSTOM_ROOT = os.getenv("CUSTOM_ROOT", r"E:\FireReg-KB")
CUSTOM_API_URL = os.getenv("CUSTOM_API_URL", "http://localhost:8000/search")
CUSTOM_CHUNKS_FILE = os.getenv("CUSTOM_CHUNKS_FILE", os.path.join(CUSTOM_ROOT, "output", "index", "chunks.json"))
CUSTOM_DOCS_DIR = os.getenv("CUSTOM_DOCS_DIR", os.path.join(CUSTOM_ROOT, "消防法律及技术文档大全"))

KB_OPTIONS = {
    "chroma": "官方知识库 (Chroma)",
    "custom": "消防法规知识库 (自建 FAISS+BM25+Rerank)",
}
