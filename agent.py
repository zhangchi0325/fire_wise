"""
LangGraph Agent — 自定义 StateGraph，暴露 Thought→Action→Observation 推理链
"""
import logging
import sys
from typing import Literal, Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

import config
from tools import search_knowledge_base, list_documents_by_category, summarize_document
from tools import set_kb_mode

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ALL_TOOLS = [search_knowledge_base, list_documents_by_category, summarize_document]


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    reasoning_steps: list[dict]  # 推理链: [{step, thought, action, observation}]


def _llm():
    return ChatOpenAI(
        model=config.DEEPSEEK_MODEL,
        openai_api_key=config.DEEPSEEK_API_KEY,
        openai_api_base=config.DEEPSEEK_BASE_URL,
        temperature=0,
    )


def _extract_tool_call(response: AIMessage) -> tuple[str, str]:
    """从 AIMessage 提取 tool_call 信息"""
    if hasattr(response, "tool_calls") and response.tool_calls:
        tc = response.tool_calls[0]
        return tc["name"], tc.get("args", {})
    return "", {}


def agent_node(state: AgentState):
    response = _llm().bind_tools(ALL_TOOLS).invoke(state["messages"])

    tool_name, tool_args = _extract_tool_call(response)
    if tool_name:
        logger.info(f"Agent → {tool_name}({tool_args})")

    return {"messages": [response]}


def tools_node(state: AgentState):
    """扩展 ToolNode — 捕获调用前后的推理步骤"""
    last_msg = state["messages"][-1]
    steps = list(state.get("reasoning_steps", []))

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        for tc in last_msg.tool_calls:
            steps.append({
                "step": len(steps) + 1,
                "thought": "Agent 决定调用工具获取更多信息",
                "action": f"{tc['name']}({tc.get('args', {})})",
                "observation": "",
            })

    # 执行 tool
    node = ToolNode(ALL_TOOLS)
    result = node.invoke(state)

    # 补 observation
    new_msgs = result.get("messages", [])
    for msg in new_msgs:
        if isinstance(msg, ToolMessage):
            obs = msg.content
            for s in reversed(steps):
                if not s["observation"]:
                    s["observation"] = obs[:500] + ("..." if len(obs) > 500 else "")
                    break

    return {"messages": new_msgs, "reasoning_steps": steps}


def agent_final_node(state: AgentState):
    """最终回答 — 总结推理过程"""
    steps = state.get("reasoning_steps", [])
    messages = state["messages"]

    # 如果有 tool 调用链，让 LLM 基于全部信息生成最终回答
    summary_prompt = HumanMessage(content=(
        "你是消防法规知识库检索助手。你的知识**完全来源于**上述工具返回的检索结果，**严禁编造**任何检索结果中不存在的信息。\n"
        "\n"
        "## ⚠️ 核心铁律\n"
        "1. 工具返回了什么就用什么，工具没返回的条文编号、数字、文件名一律不得杜撰\n"
        "2. 如果所有工具返回的结果都不足以回答用户问题，直接说「抱歉，未检索到相关信息」，不要编造\n"
        "3. 每条关键信息标注来源（文件名），让回答可核查\n"
        "\n"
        "## 回答策略\n"
        "- 具体条文/技术要求 → 引用检索结果中的原文 + 条文编号\n"
        "- 文档摘要/概述 → 结构化摘要（文档标识 → 核心要点 → 关键条款）\n"
        "- 目录/浏览（如\"有哪些...\"） → 列出清单，附简要说明\n"
        "- 综合对比/分析 → 先分别引述，再综合分析\n"
        "\n"
        "检索结果不足则诚实告知，有余则给出进一步查询建议。"
    ))
    response = _llm().invoke(messages + [summary_prompt])
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "final", END]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    # 如果有推理步骤但还没生成最终回答，走 final 节点
    if state.get("reasoning_steps"):
        return "final"
    return END


def should_go_final(state: AgentState) -> Literal["agent", END]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "agent"
    return END


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("final", agent_final_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges("agent", should_continue, {
        "tools": "tools",
        "final": "final",
        END: END,
    })

    graph.add_conditional_edges("tools", should_go_final, {
        "agent": "agent",
        END: "final",
    })

    graph.add_edge("final", END)

    return graph.compile()


def run_agent(question: str, kb_mode: str = "chroma") -> tuple[str, list[dict]]:
    """
    返回 (answer, reasoning_steps)
    """
    set_kb_mode(kb_mode)
    app = build_agent()
    result = app.invoke({"messages": [HumanMessage(content=question)], "reasoning_steps": []})

    last_msg = result["messages"][-1]
    answer = last_msg.content
    steps = result.get("reasoning_steps", [])

    return answer, steps


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    test_q = "建筑消防设施的维护管理有什么要求？"
    print(f"问题: {test_q}")
    answer, steps = run_agent(test_q)

    if steps:
        print("\n推理链:")
        for s in steps:
            print(f"  Step {s['step']}: {s['action']}")

    print(f"\n回答:\n{answer}")
