"""
文档摄入脚本（支持断点续跑）
LlamaIndex 读取+分块 → HuggingFace bge-m3 本地向量化 → ChromaDB 持久化
"""
import os
import json
import time
import pickle
import logging
from pathlib import Path
from collections import Counter

from llama_index.core import Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, VectorStoreIndex, SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

Settings.llm = None
Settings.embed_model = HuggingFaceEmbedding(
    model_name=config.EMBED_MODEL,
    max_length=512,
    embed_batch_size=32,
    device=config.EMBED_DEVICE,
)

CHECKPOINT_FILE = os.path.join(os.path.dirname(__file__), "ingest_checkpoint.json")
CHUNKS_PICKLE = os.path.join(os.path.dirname(__file__), "ingest_chunks.pkl")

DATA_DIRS = [
    os.path.join(os.path.dirname(__file__), "消防法律及技术文档大全"),
    os.path.join(os.path.dirname(__file__), "消防队案件信息"),
]


def extract_category(file_path: str) -> str:
    path = Path(file_path)
    parts = path.parts
    for i, p in enumerate(parts):
        if p in ("消防法律及技术文档大全", "消防队案件信息"):
            if i + 1 < len(parts):
                return parts[i + 1]
            break
    return "其他"


def file_metadata_fn(file_path: str) -> dict:
    path = Path(file_path)
    return {
        "source_file": path.name,
        "file_path": file_path,
        "category": extract_category(file_path),
        "page_num": 1,
        "chunk_id": "",
    }


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"embedded_chunks": 0, "total_chunks": 0}


def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


def collect_files():
    all_files = []
    for data_dir in DATA_DIRS:
        if not os.path.exists(data_dir):
            continue
        for root, dirs, files in os.walk(data_dir):
            for f in files:
                ext = Path(f).suffix.lower()
                if ext in (".mp4", ".chm"):
                    continue
                all_files.append(os.path.join(root, f))
    return all_files


def build_nodes():
    """阶段1: 加载+分块 → 保存到 pickle，返回 nodes 列表"""
    if os.path.exists(CHUNKS_PICKLE):
        logger.info("发现已缓存的 chunks，跳过加载+分块阶段")
        with open(CHUNKS_PICKLE, "rb") as f:
            return pickle.load(f)

    logger.info("阶段1: 加载文档 + 分块...")
    all_files = collect_files()
    logger.info(f"文件数: {len(all_files)}")

    reader = SimpleDirectoryReader(input_files=all_files, file_metadata=file_metadata_fn)
    documents = reader.load_data()
    logger.info(f"加载文档数: {len(documents)}")

    # 补充 metadata + 统计
    category_counter = Counter()
    for doc in documents:
        file_path = doc.metadata.get("file_path", "")
        doc.metadata["source_file"] = Path(file_path).name if file_path else "unknown"
        doc.metadata["file_path"] = file_path
        doc.metadata["category"] = extract_category(file_path)
        doc.metadata["page_num"] = doc.metadata.get("page_label", 1)
        doc.metadata["chunk_id"] = ""
        category_counter[doc.metadata["category"]] += 1

    for cat, cnt in sorted(category_counter.items()):
        logger.info(f"  {cat}: {cnt} 个文档")

    # 分块
    splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)

    valid_nodes = []
    for node in nodes:
        text = (node.text or "").strip()
        if len(text) < 10:
            continue
        if len(text) > 4096:
            node.text = text[:4096]
        clean_meta = {}
        for k, v in node.metadata.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                clean_meta[k] = v
            else:
                clean_meta[k] = str(v)
        node.metadata = clean_meta
        valid_nodes.append(node)

    # 补 chunk_id
    source_counter = Counter()
    for node in valid_nodes:
        source_file = node.metadata.get("source_file", "unknown")
        source_counter[source_file] += 1
        stem = Path(source_file).stem
        node.metadata["chunk_id"] = f"{stem}_chunk_{source_counter[source_file]:05d}"

    logger.info(f"分块: {len(nodes)} → 有效 {len(valid_nodes)}")

    # 缓存到 pickle
    with open(CHUNKS_PICKLE, "wb") as f:
        pickle.dump(valid_nodes, f)
    logger.info(f"chunks 已缓存到 {CHUNKS_PICKLE}")

    return valid_nodes


def embed_and_store(nodes):
    """阶段2: 逐批向量化+直接写入 Chroma，支持断点续跑"""
    ckpt = load_checkpoint()
    ckpt["total_chunks"] = len(nodes)
    save_checkpoint(ckpt)

    start_idx = ckpt["embedded_chunks"]
    remaining = nodes[start_idx:]

    if not remaining:
        logger.info("所有 chunks 已完成，跳过向量化阶段")
        return

    logger.info(f"阶段2: 向量化+写入 ({start_idx}/{len(nodes)} 已完成，剩余 {len(remaining)})")

    chroma_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    try:
        chroma_collection = chroma_client.get_collection(config.CHROMA_COLLECTION_NAME)
        logger.info("使用已有 Chroma 集合")
    except Exception:
        chroma_collection = chroma_client.create_collection(config.CHROMA_COLLECTION_NAME)
        logger.info("创建新 Chroma 集合")

    embed_model = Settings.embed_model
    BATCH = 100  # 每批 100 chunk，降低 GPU 显存压力

    for bi in range(0, len(remaining), BATCH):
        batch = remaining[bi:bi + BATCH]
        batch_num = bi // BATCH + 1
        total_batches = (len(remaining) + BATCH - 1) // BATCH
        t0 = time.time()

        texts = [node.text for node in batch]
        metadatas = [node.metadata for node in batch]
        ids = [node.metadata["chunk_id"] for node in batch]

        # 向量化
        embeddings = embed_model.get_text_embedding_batch(texts)

        # 直接写入 Chroma（跳过 LlamaIndex 索引重建）；upsert 让断点重跑更稳。
        chroma_collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        elapsed = time.time() - t0
        ckpt["embedded_chunks"] = start_idx + bi + len(batch)
        save_checkpoint(ckpt)
        logger.info(f"批次 {batch_num}/{total_batches} ({len(batch)} chunks, {elapsed:.1f}s) → 总进度 {ckpt['embedded_chunks']}/{len(nodes)}")


def main():
    start_ts = time.time()
    logger.info("=" * 60)
    logger.info("开始文档摄入（支持断点续跑）")

    nodes = build_nodes()
    embed_and_store(nodes)

    # 清理临时文件
    if os.path.exists(CHUNKS_PICKLE):
        os.remove(CHUNKS_PICKLE)
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    elapsed = time.time() - start_ts
    logger.info(f"摄入完成！耗时 {elapsed:.1f}s")
    logger.info(f"  - chunk 总数: {len(nodes)}")
    logger.info(f"  - 向量库路径: {config.CHROMA_PERSIST_DIR}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
