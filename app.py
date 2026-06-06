"""
Streamlit Web UI — 消防法规智能问答系统
"""
# ── 必须在任何其他 import 之前修复 sqlite3（ChromaDB 要求 >= 3.35.0） ──
import sys
try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

import hashlib
import html
import logging
import os
import platform
import subprocess
from pathlib import Path

import streamlit as st

# ── 简易访问密码（从 .env 读取，没有则默认关闭） ──
if not st.session_state.get("authenticated"):
    password = os.getenv("APP_PASSWORD", "")
    if password:
        with st.container():
            st.title("🔒  FireWise 消防法规问答系统")
            st.text_input("请输入访问密码", type="password", key="pw_input")
            if st.button("登录"):
                if st.session_state.pw_input == password:
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("密码错误")
        st.stop()

import config
from agent import run_agent
from rag_engine import query as rag_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="消防法规智能问答系统",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _open_file(path: str):
    """跨平台打开文件"""
    try:
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.run(["open", path], check=True)
        else:  # Linux
            subprocess.run(["xdg-open", path], check=True)
    except Exception:
        pass  # 静默失败，不干扰用户体验


st.markdown("""
<style>
    :root {
        --bg: #f5f6f8;
        --surface: #ffffff;
        --surface-2: #f9fafb;
        --ink: #171717;
        --muted: #6b7280;
        --line: #e5e7eb;
        --red: #c92a2a;
        --red-soft: #fff1f1;
        --teal: #0f766e;
        --teal-soft: #ecfdf5;
        --amber: #b7791f;
        --amber-soft: #fff8e6;
        --blue: #1d4ed8;
        --blue-soft: #eff6ff;
        --shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background:
            linear-gradient(180deg, #f8fafc 0%, #f4f6f8 42%, #f6f7f9 100%);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.82);
        backdrop-filter: blur(16px);
        border-bottom: 1px solid rgba(229, 231, 235, 0.75);
    }

    .block-container {
        max-width: 1240px;
        padding-top: 1.25rem;
        padding-bottom: 6rem;
    }

    [data-testid="stSidebar"] {
        background: #101418;
        border-right: 1px solid #20262d;
    }

    [data-testid="stSidebar"] * {
        color: #eef2f7;
    }

    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label {
        color: #cbd5e1 !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [role="radiogroup"] {
        background: #171d23;
        border: 1px solid #2a333d;
        border-radius: 8px;
    }

    .app-shell {
        display: flex;
        flex-direction: column;
        gap: 1rem;
    }

    .product-header {
        position: relative;
        overflow: hidden;
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: var(--shadow);
    }

    .product-header::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 4px;
        background: linear-gradient(90deg, var(--red), var(--teal), var(--blue));
    }

    .header-inner {
        display: grid;
        grid-template-columns: 1fr auto;
        gap: 1rem;
        align-items: end;
        padding: 1.25rem 1.35rem 1.05rem;
    }

    .eyebrow {
        color: var(--red);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .title {
        color: var(--ink);
        font-size: clamp(1.65rem, 2.6vw, 2.35rem);
        font-weight: 850;
        line-height: 1.12;
        margin: 0;
        letter-spacing: 0;
    }

    .subtitle {
        color: var(--muted);
        margin-top: 0.55rem;
        font-size: 0.94rem;
        line-height: 1.55;
    }

    .header-pills {
        display: flex;
        flex-wrap: wrap;
        justify-content: flex-end;
        gap: 0.45rem;
        min-width: 270px;
    }

    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        min-height: 32px;
        padding: 0.35rem 0.62rem;
        border-radius: 999px;
        border: 1px solid var(--line);
        background: var(--surface-2);
        color: #374151;
        font-size: 0.78rem;
        font-weight: 720;
        white-space: nowrap;
    }

    .pill.red { background: var(--red-soft); color: #9f1d1d; border-color: #ffd6d6; }
    .pill.teal { background: var(--teal-soft); color: #0f766e; border-color: #c7f3e3; }
    .pill.blue { background: var(--blue-soft); color: #1d4ed8; border-color: #dbeafe; }
    .pill.amber { background: var(--amber-soft); color: #92400e; border-color: #fde7a3; }

    .metrics-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
    }

    .metric-tile {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.9rem 1rem;
        min-height: 92px;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.045);
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.76rem;
        font-weight: 760;
        margin-bottom: 0.42rem;
    }

    .metric-value {
        color: var(--ink);
        font-size: 1.45rem;
        font-weight: 850;
        line-height: 1.12;
    }

    .metric-note {
        color: var(--muted);
        font-size: 0.76rem;
        margin-top: 0.35rem;
        line-height: 1.35;
    }

    .workspace-panel {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: var(--shadow);
        padding: 0.9rem 1rem 1rem;
    }

    .toolbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid var(--line);
        margin-bottom: 0.75rem;
    }

    .toolbar-title {
        color: var(--ink);
        font-weight: 830;
        font-size: 0.98rem;
    }

    .toolbar-subtitle {
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 0.1rem;
    }

    .empty-state {
        border: 1px dashed #cbd5e1;
        border-radius: 8px;
        background: #fbfcfd;
        padding: 1rem;
        color: #475569;
        margin: 0.75rem 0 0.25rem;
    }

    .quick-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin-top: 0.8rem;
    }

    .quick-chip {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: 0.75rem;
        color: #334155;
        font-size: 0.84rem;
        line-height: 1.42;
        min-height: 70px;
    }

    .citation-bar {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.55rem;
        color: var(--muted);
        padding: 0.55rem 0 0.2rem;
        font-size: 0.8rem;
    }

    .source-card {
        background: #ffffff;
        border: 1px solid var(--line);
        border-left: 4px solid var(--red);
        border-radius: 8px;
        padding: 0.74rem 0.82rem;
        margin: 0.28rem 0;
        min-height: 74px;
    }

    .source-card .file-name {
        color: #111827;
        font-size: 0.88rem;
        font-weight: 780;
        line-height: 1.35;
    }

    .source-card .file-meta {
        color: var(--muted);
        font-size: 0.76rem;
        line-height: 1.45;
        margin-top: 0.28rem;
        word-break: break-all;
    }

    .reason-step {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #ffffff;
        padding: 0.85rem;
        margin: 0.45rem 0;
    }

    .reason-step-title {
        color: var(--ink);
        font-weight: 820;
        font-size: 0.86rem;
        margin-bottom: 0.32rem;
    }

    .reason-step-text {
        color: #475569;
        font-size: 0.82rem;
        line-height: 1.55;
        margin: 0.26rem 0;
    }

    .sidebar-brand {
        border: 1px solid #2a333d;
        border-radius: 8px;
        background: #151b21;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .sidebar-brand-title {
        color: #ffffff;
        font-weight: 850;
        font-size: 1.05rem;
        line-height: 1.35;
    }

    .sidebar-brand-sub {
        color: #94a3b8;
        font-size: 0.78rem;
        margin-top: 0.35rem;
        line-height: 1.45;
    }

    .side-section-title {
        color: #94a3b8;
        font-size: 0.72rem;
        font-weight: 820;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 1rem 0 0.45rem;
    }

    .side-status {
        display: grid;
        gap: 0.48rem;
        margin: 0.35rem 0 0.7rem;
    }

    .side-status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        background: #151b21;
        border: 1px solid #2a333d;
        border-radius: 8px;
        padding: 0.58rem 0.65rem;
    }

    .side-status-label {
        color: #cbd5e1;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .side-status-value {
        color: #f8fafc;
        font-size: 0.76rem;
        font-weight: 760;
        text-align: right;
    }

    .status-dot {
        display: inline-flex;
        width: 8px;
        height: 8px;
        border-radius: 99px;
        background: #22c55e;
        box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.12);
        margin-right: 0.35rem;
        vertical-align: middle;
    }

    .status-dot.warn {
        background: #f59e0b;
        box-shadow: 0 0 0 4px rgba(245, 158, 11, 0.14);
    }

    .sidebar-caption {
        color: #94a3b8;
        font-size: 0.75rem;
        line-height: 1.45;
        margin-top: 0.9rem;
    }

    .stChatMessage {
        border-radius: 8px;
        border: 1px solid rgba(229, 231, 235, 0.92);
        background: rgba(255, 255, 255, 0.82);
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.035);
        margin-bottom: 0.72rem;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border-left: 4px solid #2563eb;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background: linear-gradient(180deg, #ffffff 0%, #fff9f6 100%);
        border-left: 4px solid var(--red);
    }

    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        box-shadow: 0 6px 14px rgba(15, 23, 42, 0.06);
    }

    [data-testid="stChatMessageAvatarUser"] {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
    }

    [data-testid="stChatMessageAvatarAssistant"] {
        background: #fff1f1;
        border: 1px solid #fecaca;
    }

    [data-testid="stChatMessageAvatarUser"] svg {
        color: #1d4ed8;
    }

    [data-testid="stChatMessageAvatarAssistant"] svg {
        color: var(--red);
    }

    [data-testid="stChatMessageAvatarUser"] svg,
    [data-testid="stChatMessageAvatarAssistant"] svg {
        width: 18px;
        height: 18px;
    }

    [data-testid="stChatMessageContent"] {
        font-size: 0.96rem;
        line-height: 1.72;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--line) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        background: #ffffff !important;
    }

    [data-testid="stExpander"] details summary {
        font-weight: 760;
        color: #334155;
        font-size: 0.88rem;
    }

    .stButton > button {
        border-radius: 8px;
        border: 1px solid #d8dee8;
        background: #ffffff;
        color: #1f2937;
        font-weight: 760;
        min-height: 38px;
    }

    .stButton > button:hover {
        border-color: var(--red);
        color: var(--red);
    }

    [data-testid="stChatInput"] {
        border-top: 1px solid rgba(229, 231, 235, 0.85);
        background: rgba(248, 250, 252, 0.88);
        backdrop-filter: blur(16px);
    }

    @media (max-width: 900px) {
        .header-inner,
        .metrics-row,
        .quick-grid {
            grid-template-columns: 1fr;
        }

        .header-pills {
            justify-content: flex-start;
            min-width: 0;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def _get_chroma_count():
    chroma_path = Path(config.CHROMA_PERSIST_DIR)
    if not chroma_path.exists():
        return None
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
        collection = client.get_collection(config.CHROMA_COLLECTION_NAME)
        return collection.count()
    except Exception:
        return None


def _get_custom_info():
    import requests
    try:
        r = requests.get(config.CUSTOM_API_URL.replace("/search", "/health"), timeout=3)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def _stable_key(*parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def _render_badge(text: str, kind: str = "") -> str:
    safe_text = html.escape(text)
    cls = f"pill {kind}".strip()
    return f'<span class="{cls}">{safe_text}</span>'


def _render_source_card(source):
    fp = source.get("file_path", "")
    file_name = source.get("file", "?")
    page = source.get("page", "?")
    pages = source.get("pages") or []
    hit_count = source.get("hit_count", 1)
    category = source.get("category", "")
    chunk_id = source.get("chunk_id", "")
    raw_score = source.get("score")
    try:
        score = float(raw_score) if raw_score is not None else None
    except (TypeError, ValueError):
        score = None
    if pages:
        page_text = "第 " + "、".join(html.escape(str(p)) for p in pages[:6]) + " 页"
        if len(pages) > 6:
            page_text += f" 等 {len(pages)} 页"
    elif page not in (None, "", 0, "0"):
        page_text = f"第 {html.escape(str(page))} 页"
    else:
        page_text = "页码未标注"

    category_text = f" · {html.escape(str(category))}" if category else ""
    hit_text = f"命中 {hit_count} 个片段" if hit_count else "命中片段"
    score_text = f" · 检索分 {score:.4f}" if score is not None else ""

    col1, col2 = st.columns([5, 1])
    with col1:
        st.markdown(
            f'<div class="source-card">'
            f'<div class="file-name">{html.escape(str(file_name))}</div>'
            f'<div class="file-meta">{page_text}{category_text} · {hit_text}{score_text}</div>'
            f'<div class="file-meta">{html.escape(str(fp))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col2:
        if fp and os.path.exists(fp):
            st.button(
                "打开",
                key=f"open_{_stable_key(chunk_id, page, fp)}",
                on_click=lambda p=fp: _open_file(p),
                use_container_width=True,
            )


def _render_citation_bar(sources, retrieval_time):
    st.markdown(
        '<div class="citation-bar">'
        f'{_render_badge(f"{len(sources)} 条引用", "red")}'
        f'{_render_badge(f"检索 {retrieval_time}s", "blue")}'
        '</div>',
        unsafe_allow_html=True,
    )


def _render_reasoning(reasoning, compact_limit: int = 500):
    with st.expander(f"查看 Agent 推理链 ({len(reasoning)} 步)"):
        for step in reasoning:
            action = html.escape(str(step.get("action", "")))
            thought = html.escape(str(step.get("thought", "")))
            observation = html.escape(str(step.get("observation", ""))[:compact_limit])
            st.markdown(
                f'<div class="reason-step">'
                f'<div class="reason-step-title">Step {step.get("step", "")}</div>'
                f'<div class="reason-step-text">{thought}</div>'
                f'<div class="reason-step-text"><strong>Action</strong> · {action}</div>'
                f'<div class="reason-step-text"><strong>Observation</strong> · {observation}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_message_payload(msg):
    st.markdown(msg["content"])

    sources = msg.get("sources")
    retrieval_time = msg.get("retrieval_time")
    if sources:
        _render_citation_bar(sources, retrieval_time)
        with st.expander("查看引用来源"):
            for source in sources:
                _render_source_card(source)

    reasoning = msg.get("reasoning_steps")
    if reasoning:
        _render_reasoning(reasoning, compact_limit=400)


def _metric(value, fallback="未连接"):
    return fallback if value in (None, "", 0) else value


with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">消防法规智能问答</div>'
        '<div class="sidebar-brand-sub">RAG 检索 · Agent 编排 · 双知识库</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section-title">Knowledge Base</div>', unsafe_allow_html=True)
    kb_mode_label = st.selectbox(
        "选择知识库",
        list(config.KB_OPTIONS.values()),
        index=0,
        label_visibility="collapsed",
    )
    kb_mode = [k for k, v in config.KB_OPTIONS.items() if v == kb_mode_label][0]

    st.markdown('<div class="side-section-title">Answer Mode</div>', unsafe_allow_html=True)
    mode = st.radio(
        "选择模式",
        ["纯 RAG 检索", "Agent 模式"],
        label_visibility="collapsed",
        help="RAG: 一次检索直接回答 | Agent: 多步推理 + 工具调用",
    )

    if kb_mode == "custom":
        active_health = _get_custom_info()  # 每次渲染侧栏时实时检测，避免启动时序问题
        embed_label = active_health.get("embed_model", "bge-small-zh-v1.5") if active_health else "未连接"
        chunk_count = active_health.get("chunk_count") if active_health else None
        dimension = active_health.get("dimension") if active_health else None
    else:
        active_health = {"status": "ok"}
        embed_label = "bge-m3"
        chunk_count = _get_chroma_count()
        dimension = 1024

    api_dot = "" if active_health else " warn"
    api_state = "ONLINE" if active_health else "OFFLINE"
    chunk_text = f"{chunk_count:,}" if chunk_count else "未索引"
    dim_text = str(_metric(dimension))

    st.markdown('<div class="side-section-title">Runtime</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-status">'
        f'<div class="side-status-row"><span class="side-status-label">API</span>'
        f'<span class="side-status-value"><span class="status-dot{api_dot}"></span>{api_state}</span></div>'
        f'<div class="side-status-row"><span class="side-status-label">Embedding</span>'
        f'<span class="side-status-value">{html.escape(str(embed_label))}</span></div>'
        f'<div class="side-status-row"><span class="side-status-label">Dimension</span>'
        f'<span class="side-status-value">{dim_text}</span></div>'
        f'<div class="side-status-row"><span class="side-status-label">Chunks</span>'
        f'<span class="side-status-value">{chunk_text}</span></div>'
        f'<div class="side-status-row"><span class="side-status-label">LLM</span>'
        f'<span class="side-status-value">{html.escape(config.DEEPSEEK_MODEL)}</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-caption">LangChain · LlamaIndex · LangGraph · DeepSeek</div>',
        unsafe_allow_html=True,
    )


kb_label = config.KB_OPTIONS[kb_mode]
chunk_display = f"{chunk_count:,}" if chunk_count else "未索引"
pipeline_display = "FAISS + BM25 + Rerank" if kb_mode == "custom" else "Chroma + bge-m3"
service_kind = "teal" if active_health else "amber"
service_text = "服务在线" if active_health else "等待连接"

st.markdown('<div class="app-shell">', unsafe_allow_html=True)
st.markdown(
    '<section class="product-header">'
    '<div class="header-inner">'
    '<div>'
    '<div class="eyebrow">Fire Regulation Intelligence</div>'
    '<h1 class="title">消防法规智能问答系统</h1>'
    f'<div class="subtitle">{html.escape(kb_label)} · {html.escape(mode)} · '
    '面向法规条文、技术标准、案卷材料的专业检索与问答</div>'
    '</div>'
    '<div class="header-pills">'
    f'{_render_badge(service_text, service_kind)}'
    f'{_render_badge(pipeline_display, "blue")}'
    f'{_render_badge(config.DEEPSEEK_MODEL, "red")}'
    '</div>'
    '</div>'
    '</section>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="metrics-row">'
    '<div class="metric-tile">'
    '<div class="metric-label">知识库规模</div>'
    f'<div class="metric-value">{chunk_display}</div>'
    '<div class="metric-note">当前可检索 chunk 数</div>'
    '</div>'
    '<div class="metric-tile">'
    '<div class="metric-label">检索策略</div>'
    f'<div class="metric-value">{html.escape(pipeline_display)}</div>'
    '<div class="metric-note">由侧栏知识库模式决定</div>'
    '</div>'
    '<div class="metric-tile">'
    '<div class="metric-label">应答模式</div>'
    f'<div class="metric-value">{html.escape(mode)}</div>'
    '<div class="metric-note">支持直接 RAG 与工具编排</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<section class="workspace-panel">'
    '<div class="toolbar">'
    '<div>'
    '<div class="toolbar-title">对话工作台</div>'
    f'<div class="toolbar-subtitle">当前上下文 · {html.escape(kb_label)}</div>'
    '</div>'
    f'<div>{_render_badge("引用可追溯", "teal")}{_render_badge("低温确定性回答", "amber")}</div>'
    '</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        '<div class="empty-state">'
        '<strong>可以直接开始提问。</strong>'
        '<div class="quick-grid">'
        '<div class="quick-chip">总结《中华人民共和国消防法》的核心内容</div>'
        '<div class="quick-chip">建筑消防设施维护管理有哪些要求</div>'
        '<div class="quick-chip">列出技术标准类文档</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    role = msg["role"]
    with st.chat_message(role):
        _render_message_payload(msg)

st.markdown('</section></div>', unsafe_allow_html=True)


if prompt := st.chat_input("请输入消防法规相关问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在检索和生成..."):
            try:
                if mode == "纯 RAG 检索":
                    result = rag_query(prompt, kb_mode=kb_mode)
                    answer = result["answer"]
                    sources = result["sources"]
                    retrieval_time = result["retrieval_time"]
                    reasoning = []
                else:
                    answer, reasoning = run_agent(prompt, kb_mode=kb_mode)
                    sources = []
                    retrieval_time = 0.0

                st.markdown(answer)

                if sources:
                    _render_citation_bar(sources, retrieval_time)
                    with st.expander("查看引用来源"):
                        for source in sources:
                            _render_source_card(source)

                if reasoning:
                    _render_reasoning(reasoning)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "retrieval_time": retrieval_time,
                    "reasoning_steps": reasoning,
                })

            except Exception as e:
                error_msg = f"查询出错: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sources": [],
                    "retrieval_time": 0.0,
                    "reasoning_steps": [],
                })
