"""
Step 2: the weather agent, but it asks YOU before running any tool.

The graph:   START -> llm --(tool call?)--> approve --(yes)--> tools -> llm ... -> END
                                               `--(no)---> llm  (told the user declined)

New ideas in this step:
- interrupt(): pauses the graph mid-node and hands a question to the human
- Command(resume=...): wakes the graph up again with the human's answer
- Command(goto=...): lets a node choose the next node itself (instead of an edge)
- The checkpointer is what makes pausing possible: the state is saved while it waits

Run:  python 02_human_approval/approval_agent.py
"""

import os
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt


# ---------- 1. Same fake tool and model as step 1 ----------
@tool
def get_weather(city: str) -> str:
    """Get today's weather forecast for a city."""
    fake = {"pune": "80% chance of rain", "bangalore": "cloudy, 40% chance of rain"}
    return fake.get(city.lower(), "sunny, 0% chance of rain")


tools = [get_weather]
model = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"))
model_with_tools = model.bind_tools(tools)

# A fixed system prompt. Keeping it identical on every call also makes it a
# stable prefix, which is exactly what prompt caching needs.
SYSTEM = (
    "You are a helpful general assistant with a weather tool. Answer non-weather "
    "questions normally, without the tool. The get_weather tool only returns TODAY's forecast. "
    "If the user asks about any other day, say you can only check today's weather, "
    "and never present today's forecast as the forecast for that day. "
    "Match certainty to the numbers: below a 50% chance of rain, say rain is possible, "
    "not 'yes'. Reply in the same language AND script the user wrote in. "
    "Example: the question 'Pune mein aaj baarish hogi kya?' is Hinglish in English "
    "letters, so reply like 'Haan, Pune mein aaj baarish ke 80% chances hain.' "
    "and NOT in Devanagari script."
)


# ---------- 2. Nodes ----------
def llm_node(state: MessagesState):
    return {"messages": [model_with_tools.invoke([("system", SYSTEM)] + state["messages"])]}


def approve_node(state: MessagesState) -> Command[Literal["tools", "llm"]]:
    """Pause and ask the human before any tool runs."""
    tool_calls = state["messages"][-1].tool_calls

    # The graph STOPS here. The state is saved by the checkpointer, and the
    # value below is handed to whoever is running the graph.
    # NOTE: when the graph resumes, this node runs again from its first line,
    # and this time interrupt() returns the human's answer instead of pausing.
    answer = interrupt(
        {"question": "Allow these tool calls?", "tool_calls": tool_calls}
    )

    if str(answer).strip().lower() in {"y", "yes"}:
        return Command(goto="tools")  # approved: run the tools

    # Declined: tell the LLM, with one reply per tool call it asked for,
    # then go back to the LLM so it can answer without the tool.
    declined = [
        ToolMessage(
            content="The user declined this tool call. Answer without it.",
            tool_call_id=tc["id"],
            name=tc["name"],
        )
        for tc in tool_calls
    ]
    return Command(goto="llm", update={"messages": declined})


# ---------- 3. Wire up the graph ----------
builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("approve", approve_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "llm")
# Same conditional check as step 1, but a tool call now goes to "approve" first.
builder.add_conditional_edges("llm", tools_condition, {"tools": "approve", END: END})
builder.add_edge("tools", "llm")
# No edges out of "approve": its Command(goto=...) decides where to go.

graph = builder.compile(checkpointer=InMemorySaver())  # pausing needs a checkpointer


# ---------- Optional tracing with Langfuse ----------
# Switches on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set
# (plus LANGFUSE_BASE_URL if you're not on the EU cloud). Nothing else changes.
def run_config(thread_id: str, tags=None):
    """Build the graph config for one conversation, with tracing if it's enabled.

    Returns (config, handler). handler is None when tracing is off.
    """
    config = {"configurable": {"thread_id": thread_id}}
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return config, None
    from langfuse.langchain import CallbackHandler

    handler = CallbackHandler()
    config["callbacks"] = [handler]  # every node and LLM call becomes a step in the trace
    config["metadata"] = {
        "langfuse_session_id": thread_id,  # groups a whole conversation together
        "langfuse_tags": tags or [],
    }
    return config, handler


def flush_traces():
    """Send any buffered traces before a short script exits."""
    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        from langfuse import get_client

        get_client().shutdown()


# ---------- 4. Run it, pausing for the human whenever asked ----------
def print_updates(stream):
    for update in stream:
        for node_name, value in update.items():
            if node_name == "__interrupt__":
                continue  # handled below
            msgs = (value or {}).get("messages", [])
            if msgs:
                last = msgs[-1]
                print(f"--- [{node_name}] {last.type}: {last.content or last.tool_calls}")
            else:
                print(f"--- [{node_name}] (no state change)")


def ask(question: str, thread_id: str):
    config, _ = run_config(thread_id, tags=["step-02"])
    print(f"\n=== USER: {question}")
    inputs = {"messages": [("user", question)]}

    while True:
        print_updates(graph.stream(inputs, config, stream_mode="updates"))

        state = graph.get_state(config)
        if not state.next:  # nothing left to run: the graph reached END
            return

        # The graph is paused. Show what it wants approval for.
        request = state.tasks[0].interrupts[0].value
        print(f"\n⏸  PAUSED at node {state.next}: {request['question']}")
        for tc in request["tool_calls"]:
            print(f"   - {tc['name']}({tc['args']})")
        answer = input("   Approve? (y/n): ")

        # Resume from exactly where it stopped, passing in the answer.
        inputs = Command(resume=answer)


if __name__ == "__main__":
    ask("Should I carry an umbrella in Pune today?", thread_id="aarush-2")
    flush_traces()
