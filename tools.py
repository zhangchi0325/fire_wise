"""
Agent Tools
- search_knowledge_base: 语义检索 (P0)
- list_documents_by_category: 按分类列出文档 (P1)
- summarize_document: 单文件摘要 (P1)
"""
from langchain.tools import tool

from rag_engine import query as rag_query
from rag_engine import get_category_stats, list_files_in_category, summarize_document_query

_kb_mode: str = "chroma"


def set_kb_mode(mode: str):
    global _kb_mode
    _kb_mode = mode


@tool
def search_knowledge_base(query: str) -> str:
    """
    搜索消防法规和知识库，获取相关法律条文、技术标准和政策文件。
    输入应为完整自然语言问题。适合回答"XXX是什么""XXX有哪些要求"等具体问题。
    """
    result = rag_query(query, kb_mode=_kb_mode)
    lines = [f"回答: {result['answer']}"]
    if result["sources"]:
        lines.append(f"\n引用来源 ({len(result['sources'])} 条, 检索耗时 {result['retrieval_time']}s):")
        for i, s in enumerate(result["sources"], 1):
            lines.append(f"  [{i}] {s['file']} (第{s['page']}页)")
    return "\n".join(lines)


@tool
def list_documents_by_category(category: str) -> str:
    """
    列出某一分类下的所有文档名称。适合用户问"有哪些XX类的文档/标准/法规"时调用。
    category 可选值示例: 技术标准类, 法律类, 法规规章类, 规范性文件类, 法律法规及规范性文件(伟哥收集), 消防队案件信息
    """
    try:
        stats = get_category_stats(kb_mode=_kb_mode)
        if category not in stats:
            available = ", ".join(stats.keys())
            return f"未找到分类 '{category}'。可用分类: {available}"

        files = list_files_in_category(category, kb_mode=_kb_mode)
        count = stats[category]
        lines = [f"分类 '{category}' 共 {count} 个文档:\n"]
        for i, f in enumerate(files, 1):
            lines.append(f"  [{i}] {f}")
        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"


@tool
def summarize_document(file_name: str) -> str:
    """
    对单个消防法规/标准/政策文件生成结构化摘要。
    输入为文件名（包含扩展名），例如 '消防法.pdf' 或 'GB 25201-2010建筑消防设施的维护管理.pdf'。
    适合用户问"总结《XXX》""《XXX》讲了什么""帮我看看XXX文件"时调用。
    """
    try:
        return summarize_document_query(file_name, kb_mode=_kb_mode)
    except Exception as e:
        return f"摘要生成失败: {e}"
