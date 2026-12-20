"""
Step 1 of the JobPilot path: a tiny LangGraph agent.

The graph:   START -> llm --(tool call?)--> tools -> llm ... -> END
- State  : the shared "notebook" (a list of chat messages)
- Nodes  : `llm` (thinks) and `tools` (acts)
- Edges  : a conditional edge after `llm`, a fixed edge from `tools` back to `llm`
- Checkpointer: saves the notebook after every step, so the agent remembers a thread

Run:  python 01_weather_agent/weather_agent.py
Needs: a free Groq key in GROQ_API_KEY (from console.groq.com/keys).
Swap models with MODEL, e.g.  MODEL="openai:gpt-4o-mini" python 01_weather_agent/weather_agent.py
By default the agent fails over to the next free model when one runs out of its daily
quota (see llm_failover.py). Your own list, tried in order:
       MODELS="groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b" python 01_weather_agent/weather_agent.py
"""

import importlib.util
import os
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


# ---------- 1. The tool (fake for now, no weather API needed) ----------
@tool
def get_weather(city: str) -> str:
    """Get today's weather forecast for a city."""
    fake = {"pune": "80% chance of rain", "bangalore": "cloudy, 40% chance of rain"}
    return fake.get(city.lower(), "sunny, 0% chance of rain")


tools = [get_weather]


# ---------- 2. The model, told which tools it may ask for ----------
# Free models have daily limits, so the agent has an ordered list of candidates and moves
# to the next one by itself when one is out (shared code in llm_failover.py).
# Qwen is left out on purpose: it's the eval's judge, and it breaks tool-call output.
DEFAULT_MODELS = [
    "groq:openai/gpt-oss-120b",          # first choice
    "groq:openai/gpt-oss-20b",           # same family, smaller, its own daily quota
    "google_genai:gemini-flash-latest",  # only if GOOGLE_API_KEY is set
    "groq:meta-models/muse-spark-open",  # only once its terms are accepted in the Groq console
]

_spec = importlib.util.spec_from_file_location(
    "llm_failover", Path(__file__).resolve().parent.parent / "llm_failover.py")
llm_failover = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_failover)


def make_model(name, rate_limiter=None):
    kwargs = {"reasoning_effort": "low"} if "muse-spark" in name else {}  # it always thinks
    return init_chat_model(name, rate_limiter=rate_limiter, **kwargs).bind_tools(tools)


# MODELS (a list) > MODEL (exactly one, no failover) > DEFAULT_MODELS.
# The eval sets model.rate_limiter before the first call; every candidate then shares it.
model = llm_failover.FailoverModel(
    llm_failover.parse_list("MODELS", "MODEL", DEFAULT_MODELS), make_model, name="agent")
model_with_tools = model  # tools are bound inside make_model, for every candidate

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


# ---------- 3. Nodes: plain functions that read state and return updates ----------
def llm_node(state: MessagesState):
    # Read the notebook, think, write one new message back.
    # MessagesState uses an "add" reducer, so this message is appended, not replaced.
    response = model_with_tools.invoke([("system", SYSTEM)] + state["messages"])
    return {"messages": [response]}


tool_node = ToolNode(tools)  # runs whatever tool calls the last LLM message asked for


# ---------- 4. Wire up the graph ----------
builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "llm")
# Conditional edge: plain Python checks "does the last message contain a tool call?"
#   yes -> "tools", no -> END
builder.add_conditional_edges("llm", tools_condition)
# Fixed edge: after a tool runs, always go back to the LLM (this is the loop)
builder.add_edge("tools", "llm")

graph = builder.compile(checkpointer=InMemorySaver())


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


# ---------- 5. Run it ----------
if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())  # paste into mermaid.live to see the graph

    config, _ = run_config("aarush-1", tags=["step-01"])  # one "conversation"

    # stream_mode="updates" prints each node's output as it finishes -> you see the loop
    for question in [
        "Should I carry an umbrella in Pune today?",
        "And what about the city I just asked about, tomorrow too?",  # memory via checkpoint
    ]:
        print(f"\n=== USER: {question}")
        for update in graph.stream(
            {"messages": [("user", question)]}, config, stream_mode="updates"
        ):
            for node_name, value in update.items():
                last = value["messages"][-1]
                print(f"--- [{node_name}] {last.type}: {last.content or last.tool_calls}")

    flush_traces()
