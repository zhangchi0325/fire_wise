# 🔥 消防法规智能问答系统

基于 **LangChain + LlamaIndex + LangGraph** 构建的 RAG + Agent 智能问答 Demo，面向消防法律法规、技术标准及案件信息的检索与咨询场景。

---

## 架构概览

系统支持**双知识库**，侧栏一键切换：

```
                        ┌─────────────────────────────┐
                        │   知识库 A: 自建 (推荐)        │
                        │   FAISS + BM25 + RRF         │
                        │   + trigram 去重             │
                        │   + parent chunk 上下文       │
                        │   + bge-m3 reranker          │
                        │   ┌──────────────────────┐   │
                        │   │  REST API (FastAPI)   │   │
                        │   │  localhost:8000       │   │
                        │   └──────────┬───────────┘   │
                        └──────────────┼───────────────┘
                                       │ HTTP
         ┌─────────────────────────────┼───────────────┐
         │                             │               │
         │  186个混合格式文件            │               │
         │  (PDF/DOC/PPT/JPG)          │               │
         │         │                   │               │
         │         ▼                   │               │
         │  ┌─────────────────────┐    │               │
         │  │  LlamaIndex (摄入层)  │    │               │
         │  │  → ChromaDB          │    │               │
         │  └──────────┬──────────┘    │               │
         │             │               │               │
         │  知识库 B: ChromaDB         │               │
         │  Chroma.as_retriever()      │               │
         │             │               │               │
         └─────────────┼───────────────┘               │
                       │                               │
                       ▼                               ▼
              ┌────────────────────┐    ┌────────────────────┐
              │  LangChain 检索层   │    │  HTTPRetriever     │
              │  Chroma Retriever  │    │  (远程调用 REST API)│
              └────────┬───────────┘    └────────┬───────────┘
                       │                         │
                       └──────────┬──────────────┘
                                  │
                                  ▼
                       ┌─────────────────────┐
                       │  PromptTemplate + LLM│
                       │  DeepSeek ChatModel  │
                       └──────────┬──────────┘
                                  │
                                  ▼
                       ┌─────────────────────┐
                       │  LangGraph Agent     │
                       │  ┌─────────────────┐ │
                       │  │ search_knowledge│ │
                       │  │    _base        │ │
                       │  │ list_documents  │ │
                       │  │  _by_category   │ │
                       │  │ summarize       │ │
                       │  │   _document     │ │
                       │  └─────────────────┘ │
                       └──────────┬──────────┘
                                  │
                                  ▼
                         Streamlit Web UI
                    RAG 模式: 检索→回答
                  Agent 模式: 展示推理链 (Thought→Action→Observation)
```

**知识库 A (自建)**: E:\FireReg-KB 项目构建的独立检索服务。离线 pipeline（Parse→Extract→Normalize→Chunk→Enrich→Index）处理后，通过 FastAPI 对外提供 HTTP 检索接口。FAISS+BM25 混合检索 + RRF 融合 + bge-m3 重排序，经过 6 轮迭代优化，chunk 自包含性 3.67/5，Recall@5=0.53。

**知识库 B (Chroma)**: 本项目的 LlamaIndex 摄入流程，SimpleDirectoryReader → SentenceSplitter → HuggingFaceEmbedding → ChromaDB。

---

## 技术栈

| 组件 | 知识库 A (自建) | 知识库 B (Chroma) |
|------|----------------|-------------------|
| Embedding | BAAI/bge-small-zh-v1.5 (512-dim) | BAAI/bge-m3 (1024-dim) |
| LLM | - | DeepSeek Chat API |
| 检索 | FAISS + BM25 + RRF 融合 | ChromaDB 向量检索 |
| Reranker | bge-m3 (Ollama) | - |
| 去重 | trigram 80% 阈值 | - |
| 上下文 | parent chunk 自动扩展 | - |
| 向量库 | FAISS IndexFlatIP | ChromaDB |
| 服务化 | FastAPI REST (端口 8000) | 本地进程内 |
| 文档摄入 | 离线 pipeline (E:\FireReg-KB) | LlamaIndex SimpleDirectoryReader |
| UI | - | Streamlit |

**知识库 A 优势**: 6 轮迭代优化，检索多样性（去重）、语义漂移抑制（reranker）、短 chunk 上下文补充（parent chunk）。

---

## RAG vs Agent 模式对比

本项目核心展示价值：**同一问题，两种模式行为完全不同**。

| 模式 | 工作流程 | 适合场景 |
|------|---------|---------|
| **纯 RAG 检索** | 用户问 → 向量检索 Top-K → 拼接上下文 → LLM 回答 | 具体条文查询、技术要点问答 |
| **Agent 模式** | 用户问 → LLM 决定调哪个 Tool → 执行 → 观察结果 → 可能再调其他 Tool → 最终回答 | 文件摘要、分类浏览、多步推理 |

```
用户: "帮我总结《消防法》"

RAG 模式:
  检索 "消防法 总结" → 5 个 chunk 碎片 → 拼成回答
  (可能不完整，一次检索覆盖不了整份文件)

Agent 模式:
  Thought: 用户要整份文件摘要，不是具体条文查询
  Action: summarize_document("消防法.pdf")
  Observation: [全文件拼接 → LLM 生成结构化摘要]
  Final Answer: 完整的结构化摘要 (立法目的、管理体制…)
```

UI 上同个问题切换模式即可对比。Agent 回答下方展开 "🧠 查看 Agent 推理链" 卡片，展示 Thought→Action→Observation 完整决策过程。

### Agent 3 个 Tool

| Tool | 功能 | 触发场景 |
|------|------|---------|
| `search_knowledge_base` | 语义检索知识库 | "XX 有什么要求""什么是 XX" |
| `list_documents_by_category` | 按分类列出文档清单 | "有哪些技术标准""列出法规类文档" |
| `summarize_document` | 对指定文件生成结构化摘要 | "总结《消防法》""XX 文件讲了什么" |

---

## 项目结构

```
E:\FireWise/
├── README.md                     # 本文档
├── requirements.txt              # Python 依赖
├── .env                          # DeepSeek API Key 配置
├── config.py                     # 全局配置常量
├── ingest.py                     # 文档摄入脚本（一次性）
├── rag_engine.py                 # RAG 检索引擎
├── tools.py                      # Agent Tools 定义
├── agent.py                      # LangGraph Agent 编排
├── app.py                        # Streamlit Web UI
├── chroma_db/                    # ChromaDB 向量库（摄入后生成）
├── hf_cache/                     # HuggingFace 模型缓存
├── 消防法律及技术文档大全/         # 数据源 1：法规标准文档
└── 消防队案件信息/                # 数据源 2：案件信息文档
```

---

## 快速开始

### 环境要求

- Python 3.10+
- NVIDIA GPU + CUDA (推荐，也可纯 CPU 运行)
- [DeepSeek API Key](https://platform.deepseek.com/)

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：
- `llama-index-core`, `llama-index-embeddings-huggingface`
- `langchain`, `langchain-chroma`, `langchain-openai`
- `langgraph`
- `chromadb`
- `sentence-transformers`, `transformers`
- `streamlit`, `python-dotenv`

### 2. 下载 Embedding 模型

bge-m3 模型约 2.2 GB，支持 HF 镜像加速：

```bash
# 设置镜像（国内用户推荐）
set HF_ENDPOINT=https://hf-mirror.com

# 下载到项目目录的 hf_cache/
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', cache_folder='hf_cache')"
```

### 3. 配置 API Key

编辑 `.env` 文件：

```
DEEPSEEK_API_KEY=sk-your-api-key-here
```

### 4. 文档摄入（只需运行一次）

```bash
python ingest.py
```

日志输出示例：

```
[INFO] 开始文档摄入 (FastEmbed + bge-m3)
[INFO] 待处理文件数: 183
[INFO] 加载文档数: 3639
[INFO] 分块: 61095 → 有效 60340
[INFO] 向量化并写入 ChromaDB ...
[INFO] 摄入完成！耗时 3477.8s
[INFO]   - chunk 总数: 60340
[INFO]   - 向量库路径: E:\FireWise\chroma_db
```

> 支持断点续跑：如果中途中断，重新运行 `python ingest.py` 即可从断点继续，不会丢失已完成进度。

### 5. （可选）启动自建知识库检索服务

使用经过 6 轮优化的自定义知识库（E:\FireReg-KB），虚拟环境：shaoxing， 需在**另一个终端**启动检索微服务：

```bash
cd E:\FireReg-KB
python pipeline/api.py
```

输出 `Loaded 29902 chunks` 表示服务就绪。Demo 侧栏切换到"消防法规知识库 (自建)"时，检索请求通过 HTTP `localhost:8000/search` 调用此服务。

> 两个项目使用**不同的虚拟环境**，通过 REST API 解耦，互不依赖。
> 不启动此服务不影响 Chroma 知识库的正常使用。

### 6. 测试 RAG 引擎

```bash
python rag_engine.py
```

将运行两个测试问题，输出检索耗时、来源文件及回答内容。

### 7. 启动 Web 界面

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501` 即可使用。

---

## 模块说明

### config.py — 全局配置

```python
EMBED_MODEL = "E:/FireWise/hf_cache/BAAI/bge-m3"  # 本地模型路径
DEEPSEEK_MODEL = "deepseek-chat"
CHROMA_PERSIST_DIR = "./chroma_db"
CUSTOM_API_URL = "http://localhost:8000/search"            # 自建知识库 API
CUSTOM_CHUNKS_FILE = r"E:\FireReg-KB\output\index\chunks.json"
KB_OPTIONS = {"chroma": "官方知识库", "custom": "自建知识库"}
```

### ingest.py — 文档摄入（两阶段 + 断点续跑）

**阶段 1**：加载 + 分块（结果缓存为 `ingest_chunks.pkl`）
- `SimpleDirectoryReader` 遍历两个数据目录
- 自动跳过 `.mp4`（视频）和 `.chm`（二进制帮助文件）
- `SentenceSplitter` 按 512 字符分块，100 字符重叠
- 每条 chunk 挂载完整 metadata：`source_file`, `file_path`, `category`, `chunk_id`, `page_num`
- metadata 值清理为非复合类型（ChromaDB 限制）

**阶段 2**：向量化 + 写入（断点记录为 `ingest_checkpoint.json`）
- 每批 100 条 chunk，GPU 向量化
- 直接调用 ChromaDB `collection.add()` 写入
- 每批完成后立即保存断点，中断可续跑

**Metadata 结构**：

```python
{
    "source_file": "消防法.pdf",
    "file_path": "E:/FireWise/消防法律及技术文档大全/法律类/中华人民共和国消防法.pdf",
    "category": "法律类",
    "chunk_id": "消防法_chunk_00125",
    "page_num": 17,
}
```

### rag_engine.py — RAG 引擎

使用 LangChain LCEL（LangChain Expression Language）构建：

1. `Chroma` retriever 从向量库检索 Top-K 相关文档
2. 中文定制 `PromptTemplate` 注入检索上下文
3. DeepSeek Chat API 生成专业回答

**返回结构体**（全链路通用）：

```python
{
    "answer": "根据《消防法》第二十八条...",
    "sources": [
        {
            "file": "消防法.pdf",
            "file_path": "E:/FireWise/.../消防法.pdf",
            "page": 17,
            "chunk_id": "消防法_chunk_0125",
            "score": 0.87,
        },
    ],
    "retrieval_time": 0.891,
}
```

### tools.py — Agent Tools (3 个，全部实现)

| Tool | 状态 | 说明 |
|------|------|------|
| `search_knowledge_base(query)` | ✅ P0 | 封装 RAG 检索，输入自然语言问题，返回结构化答案+来源 |
| `list_documents_by_category(category)` | ✅ P0 | 按分类列出文档清单，从 ChromaDB metadata 聚合或自建 chunks.json 读取 |
| `summarize_document(file_name)` | ✅ P0 | 取指定文件全部 chunk，拼接后交 LLM 生成结构化摘要 |

通过 `set_kb_mode()` 全局切换知识库，3 个 Tool 均支持双知识库。

### agent.py — LangGraph Agent（自定义 StateGraph）

基于自定义 StateGraph，3 节点：

```
agent_node (LLM 决策，bind 3 个 Tool)
    ↓
tools_node (执行 Tool + 记录推理步骤)
    ↓
agent_node (继续决策 或 → final_node)
    ↓
final_node (综合所有信息生成最终回答)
```

`run_agent(question, kb_mode)` 返回 `(answer, reasoning_steps)`：
- `answer`: 最终回答文本
- `reasoning_steps`: `[{step, thought, action, observation}]` 推理链，UI 端可直接渲染

### app.py — Streamlit UI

- **左侧栏**：模型状态、向量库信息（chunk 总数）、RAG/Agent 模式切换
- **对话区**：聊天界面，RAG 模式下展示引用来源，Agent 模式下展示推理链卡片
- **来源展示**：文件名 + 页码 + 完整路径，支持一键点击打开原文（Windows `os.startfile`）
- **推理链展示**：Agent 回答下方展开"🧠 查看 Agent 推理链"卡片，展示 Thought→Action→Observation

---

## 数据概况

| 目录 | 内容 | 格式 |
|------|------|------|
| 技术标准类 | GB 国家标准、DB 地方标准、行业规程 | PDF/DOC/PPT/JPG |
| 法律类 | 消防法、安全生产法等 | PDF |
| 法规规章类 | 建设工程消防管理条例等 | PDF/DOC |
| 规范性文件类 | 方舱医院消防安全要则等 | PDF/DOC/JPG |
| 法律法规及规范性文件 | 公安部令、应急部令、浙江省条例等 | PDF/DOC/DOCX |
| 消防队案件信息 | 处罚决定书、询问笔录、检查记录等 | PDF |

- 文件总数：183（跳过 2 个 MP4 视频、1 个 CHM）
- 文档解析数：3639（PDF 每页为一文档）
- 向量化 chunk 数：60340

---

## 性能参考

| 阶段 | 耗时 | 说明 |
|------|------|------|
| 文档加载+分块 | ~1 分钟 | 183 文件 → 60340 chunks |
| 向量化+写入 | ~57 分钟 | GPU (bge-m3), 100 chunks/批, 603 批 |
| 单次检索 | <1 秒 | ChromaDB + bge-m3 GPU |
| 单次 LLM 生成 | 3-10 秒 | DeepSeek Chat API |
| 完整 Agent 对话 | 10-30 秒 | 检索 + LLM 多轮推理 |

> 性能受 GPU 型号、网络延迟、DeepSeek API 响应速度影响。

---

## 扩展方向

- [x] Hybrid Search：BM25 关键词 + 语义向量混合检索 (知识库 A 已实现)
- [x] Rerank：bge-m3 重排序提升 Top-K 精度 (知识库 A 已实现)
- [x] 双知识库：侧栏一键切换 Chroma / 自建 (已实现)
- [x] 微服务化：FastAPI 检索服务 (知识库 A, 端口 8000)
- [x] Parent Chunk：短 chunk 自动附加上下文 (知识库 A 已实现)
- [x] 去重：trigram 检索结果去重 (知识库 A 已实现)
- [x] P1 Tools：实现 `list_documents_by_category`、`summarize_document` (已实现)
- [ ] Evaluation：LLM Judge 全量 + Recall@K 量化指标收集
- [ ] 多格式增强：接入 Whisper 转录 MP4 视频内容

---

## 常见问题

**Q: 摄入时提示显存不足？**

减小 `ingest.py` 中的 `BATCH` 值（默认 100）和 `embed_batch_size`（默认 32）。

**Q: 检索结果不够精准？**

- 调整 `config.py` 中的 `RETRIEVER_K`、`CHUNK_SIZE`、`CHUNK_OVERLAP`
- 后续增加 Hybrid Search + Rerank 可显著改善

**Q: 摄入中途中断怎么办？**

直接重新运行 `python ingest.py`，断点机制会自动从上次中断处继续。如需重新开始，删除 `chroma_db/`、`ingest_chunks.pkl`、`ingest_checkpoint.json` 三个文件。

**Q: 如何更换 Embedding 模型？**

修改 `config.py` 中的 `EMBED_MODEL` 路径，指向新的本地模型目录即可。
