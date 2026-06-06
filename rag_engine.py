"""
LangChain RAG 引擎
ChromaDB / 自建FAISS+BM25 双检索 + DeepSeek LLM 生成
返回统一结构体: {answer, sources, retrieval_time}
同时提供元数据查询（分类统计、文档列表、文档摘要）
"""
# ── ChromaDB sqlite3 兼容补丁（Docker 环境必需） ──
import sys
try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

import os
import json
import time
import logging
from pathlib import Path
from functools import lru_cache

import requests
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CUSTOM_PROMPT = PromptTemplate.from_template(
    "你是一位消防法规知识库检索助手。你的知识**完全来源于**下方提供的检索结果，你**不具备**检索结果之外的消防法规知识。\n"
    "\n"
    "## ⚠️ 核心铁律（违反即为错误回答）\n"
    "1. **严禁编造**：检索结果中没有提到的条文编号、数字、日期、文件名称，一律不得凭空杜撰。\n"
    "   错误示例：「根据《消防法》第二十八条...」—— 如果检索结果里没有第二十八条的内容，这句话就是编造。\n"
    "2. **逐条溯源**：你写的每一句话，都必须能对应到下方检索结果中的某一条 chunk。回答时在关键信息后标注来源编号，如【来源：XX文件】。\n"
    "3. **检索结果为空或不相关时**：不要强行回答。直接回复：\n"
    "   「抱歉，知识库中未检索到与您问题直接相关的法规条文。建议您尝试更换关键词查询，或联系管理员补充相关文档。」\n"
    "4. **不确定就是不知道**：如果你不确定检索结果是否真的支持某个结论，宁可不说，也不要说可能错误的信息。\n"
    "\n"
    "## 法规效力层级（仅用于判断检索结果中的信息权重，不是让你去回忆法律）\n"
    "法律 > 行政法规 > 部门规章/地方性法规 > 国家标准(GB，强制性) > 推荐性国标(GB/T) > 行业/地方标准(DB) > 规范性文件\n"
    "\n"
    "## 检索结果（你的唯一知识来源）\n"
    "{context}\n"
    "\n"
    "## 用户问题\n"
    "{question}\n"
    "\n"
    "请先判断检索结果是否与问题相关，再决定是回答还是告知未找到。每一步引用必须可核查。"
)

SUMMARIZE_PROMPT = PromptTemplate.from_template(
    "你是一位专业的消防法规分析师。请对以下文档生成高质量的结构化摘要。\n"
    "\n"
    "## 文档名称\n"
    "{file_name}\n"
    "\n"
    "## 文档内容（片段拼接）\n"
    "{content}\n"
    "\n"
    "## 输出要求\n"
    "根据文档类型，按以下结构输出摘要（控制在 800 字以内）：\n"
    "\n"
    "### 1. 文档标识\n"
    "- 完整名称\n"
    "- 标准/文号（如 GB 50016、公消〔201X〕XX号等，务必提取）\n"
    "- 发布机构 / 施行日期（如可识别）\n"
    "- 文档类型：法律 / 行政法规 / 部门规章 / 国家标准(GB/GB/T) / 地方标准(DB) / 规范性文件 / 案件材料\n"
    "\n"
    "### 2. 适用范围与法律效力\n"
    "- 适用于哪些场所/主体/行为\n"
    "- 强制性还是推荐性\n"
    "- 是否有替代/废止关系（如 GB 50016-2014 替代 GBJ 16-87 等）\n"
    "\n"
    "### 3. 核心内容要点（4~6 条）\n"
    "- 若是法规/标准：提炼关键制度、技术要求、分类方法\n"
    "- 若是案件材料：提炼基本案情、法律依据、处理决定\n"
    "\n"
    "### 4. 关键条款/技术参数速查\n"
    "- 列出最重要的条款编号及一句话要点\n"
    "- 若为技术标准，列出关键数值指标（如防火间距、疏散宽度、耐火等级等）\n"
    "\n"
    "请用中文输出，避免空泛描述，力求每条信息可追溯至文档原文。"
)


class HTTPRetriever(BaseRetriever):
    """通过 HTTP 调用自建知识库检索 API"""
    api_url: str = ""
    top_k: int = 5

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        try:
            resp = requests.get(self.api_url, params={"q": query, "k": self.top_k}, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            docs = []
            for r in data.get("results", []):
                chunk_id = r.get("chunk_id", "")
                local_chunk = _custom_chunk_lookup().get(chunk_id, {})
                local_meta = local_chunk.get("metadata", {})

                source = r.get("source") or local_meta.get("source", "unknown")
                category = r.get("category") or local_meta.get("category", "")
                page = r.get("page") or local_meta.get("page", 0)
                docs.append(Document(
                    page_content=r["content"],
                    metadata={
                        "source_file": source,
                        "file_path": _resolve_custom_source_path(source, category),
                        "page_num": page,
                        "chunk_id": chunk_id,
                        "score": r.get("score", 0),
                        "breadcrumb": r.get("breadcrumb", ""),
                        "category": category,
                    },
                ))
            return docs
        except Exception as e:
            logger.error(f"HTTPRetriever error: {e}")
            return []


# ── 元数据查询辅助 ──

def _get_chroma_client():
    """轻量 ChromaDB client 连接（不做 embedding 初始化）"""
    import chromadb
    return chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)


def _get_chroma_categories() -> list[str]:
    """获取 ChromaDB 中所有唯一下划线类别的值"""
    client = _get_chroma_client()
    coll = client.get_collection(config.CHROMA_COLLECTION_NAME)
    # 分批获取 metadata 避免 SQLite 变量限制
    all_cats = set()
    offset = 0
    batch = 5000
    while True:
        result = coll.get(include=["metadatas"], limit=batch, offset=offset)
        if not result["metadatas"]:
            break
        for m in result["metadatas"]:
            all_cats.add(m.get("category", "未分类"))
        offset += batch
    return sorted(all_cats)


def _load_custom_chunks():
    """加载自建知识库的 chunks.json"""
    chunks_path = config.CUSTOM_CHUNKS_FILE
    if not os.path.exists(chunks_path):
        return []
    with open(chunks_path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _custom_chunk_lookup() -> dict[str, dict]:
    """Build a chunk_id -> chunk map for enriching older custom API responses."""
    lookup = {}
    for chunk in _load_custom_chunks():
        chunk_id = chunk.get("chunk_id", "")
        if chunk_id:
            lookup[chunk_id] = chunk
    return lookup


@lru_cache(maxsize=1024)
def _resolve_custom_source_path(source: str, category: str = "") -> str:
    """Best-effort path lookup for files served by the custom knowledge base."""
    if not source:
        return ""

    roots = []
    if category:
        roots.append(Path(config.CUSTOM_DOCS_DIR) / category)
    roots.append(Path(config.CUSTOM_DOCS_DIR))

    for root in roots:
        candidate = root / source
        if candidate.exists():
            return str(candidate)

    docs_root = Path(config.CUSTOM_DOCS_DIR)
    if docs_root.exists():
        matches = list(docs_root.rglob(source))
        if matches:
            return str(matches[0])

    return source


def get_category_stats(kb_mode: str = "chroma") -> dict:
    """返回各类别文档数量统计"""
    if kb_mode == "custom":
        chunks = _load_custom_chunks()
        cats = {}
        for c in chunks:
            cat = c.get("metadata", {}).get("category", "未分类")
            src = c.get("metadata", {}).get("source", "unknown")
            cats.setdefault(cat, set()).add(src)
        return {k: len(v) for k, v in sorted(cats.items())}
    else:
        client = _get_chroma_client()
        coll = client.get_collection(config.CHROMA_COLLECTION_NAME)
        cats = {}
        offset = 0
        batch = 5000
        while True:
            result = coll.get(include=["metadatas"], limit=batch, offset=offset)
            if not result["metadatas"]:
                break
            for m in result["metadatas"]:
                cat = m.get("category", "未分类")
                src = m.get("source_file", "unknown")
                cats.setdefault(cat, set()).add(src)
            offset += batch
        return {k: len(v) for k, v in sorted(cats.items())}


def list_files_in_category(category: str, kb_mode: str = "chroma") -> list[str]:
    """列出某分类下所有唯一文档名（前 50 条）"""
    if kb_mode == "custom":
        chunks = _load_custom_chunks()
        files = set()
        for c in chunks:
            if c.get("metadata", {}).get("category") == category:
                files.add(c.get("metadata", {}).get("source", "unknown"))
        return sorted(files)[:50]
    else:
        client = _get_chroma_client()
        coll = client.get_collection(config.CHROMA_COLLECTION_NAME)
        files = set()
        offset = 0
        batch = 5000
        while True:
            result = coll.get(include=["metadatas"], limit=batch, offset=offset)
            if not result["metadatas"]:
                break
            for m in result["metadatas"]:
                if m.get("category") == category:
                    files.add(m.get("source_file", "unknown"))
            offset += batch
        return sorted(files)[:50]  # 限制返回数量，避免 context 过长


def get_chunks_for_file(file_name: str, kb_mode: str = "chroma") -> list[str]:
    """获取某文件的所有 chunk 文本（按页码排序）"""
    if kb_mode == "custom":
        chunks = _load_custom_chunks()
        matched = [c for c in chunks if file_name in c.get("metadata", {}).get("source", "")]
        matched.sort(key=lambda c: c.get("metadata", {}).get("page", 0))
        return [c["content"] for c in matched]
    else:
        client = _get_chroma_client()
        coll = client.get_collection(config.CHROMA_COLLECTION_NAME)
        items = []
        offset = 0
        batch = 5000
        while True:
            result = coll.get(include=["metadatas", "documents"], limit=batch, offset=offset)
            if not result["metadatas"]:
                break
            for m, d in zip(result["metadatas"], result["documents"]):
                if m.get("source_file") == file_name:
                    items.append((m.get("page_num", 1), d))
            offset += batch
        items.sort(key=lambda x: x[0])
        return [d for _, d in items]


def summarize_document_query(file_name: str, kb_mode: str = "chroma") -> str:
    """对指定文件生成摘要"""
    chunks_text = get_chunks_for_file(file_name, kb_mode)
    if not chunks_text:
        return f"未找到文件 '{file_name}' 的内容。请确认文件名是否准确。"

    # 拼接 chunk（控制总长度）
    combined = "\n\n---\n\n".join(chunks_text)
    if len(combined) > 32000:
        combined = combined[:32000] + "\n\n[... 文档过长，已截断 ...]"

    llm = _build_llm()
    prompt_text = SUMMARIZE_PROMPT.format(file_name=file_name, content=combined)
    return llm.invoke(prompt_text).content


# ── 检索 + LLM ──

_chroma_retriever = None

def _build_retriever(kb_mode: str = "chroma"):
    global _chroma_retriever
    if kb_mode == "custom":
        logger.info(f"使用自建知识库: {config.CUSTOM_API_URL}")
        return HTTPRetriever(api_url=config.CUSTOM_API_URL, top_k=config.RETRIEVER_K)

    if _chroma_retriever is not None:
        return _chroma_retriever

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        model_kwargs={"device": config.EMBED_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )
    _chroma_retriever = vector_store.as_retriever(search_kwargs={"k": config.RETRIEVER_K})
    logger.info("Chroma retriever 已缓存（全局单例）")
    return _chroma_retriever


def _build_llm():
    return ChatOpenAI(
        model=config.DEEPSEEK_MODEL,
        openai_api_key=config.DEEPSEEK_API_KEY,
        openai_api_base=config.DEEPSEEK_BASE_URL,
        temperature=0,
        max_tokens=2048,
    )


def _format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def _extract_sources(docs):
    """Collapse chunk-level hits into readable file-level citations."""
    grouped = {}
    for d in docs:
        file_name = d.metadata.get("source_file", "unknown")
        file_path = d.metadata.get("file_path", "")
        key = file_path or file_name
        page = d.metadata.get("page_num", 0)
        score = d.metadata.get("score", 0.0) or 0.0

        item = grouped.setdefault(key, {
            "file": file_name,
            "file_path": file_path,
            "page": page,
            "pages": [],
            "chunk_id": d.metadata.get("chunk_id", ""),
            "chunk_ids": [],
            "score": None,
            "category": d.metadata.get("category", ""),
            "hit_count": 0,
        })
        item["hit_count"] += 1
        if "score" in d.metadata and d.metadata.get("score") is not None:
            item["score"] = max(item["score"] or 0.0, float(score))

        chunk_id = d.metadata.get("chunk_id", "")
        if chunk_id:
            item["chunk_ids"].append(chunk_id)
        if page not in (None, "", 0, "0") and page not in item["pages"]:
            item["pages"].append(page)

    sources = []
    for item in grouped.values():
        item["pages"] = sorted(item["pages"], key=lambda x: str(x))
        item["page"] = item["pages"][0] if item["pages"] else item.get("page", 0)
        if item["score"] is not None:
            item["score"] = round(item["score"], 4)
        sources.append(item)

    sources.sort(key=lambda x: x["score"] if x["score"] is not None else -1, reverse=True)
    return sources


def query(question: str, kb_mode: str = "chroma") -> dict:
    retriever = _build_retriever(kb_mode)
    llm = _build_llm()

    t0 = time.time()
    docs = retriever.invoke(question)
    retrieval_time = round(time.time() - t0, 3)

    context = _format_docs(docs)
    prompt_text = CUSTOM_PROMPT.format(context=context, question=question)
    answer = llm.invoke(prompt_text).content

    sources = _extract_sources(docs)

    output = {
        "answer": answer,
        "sources": sources,
        "retrieval_time": retrieval_time,
    }

    logger.info(f"查询完成 | 检索耗时: {retrieval_time}s | 来源: {len(sources)} 条")
    return output
