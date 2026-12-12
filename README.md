# JobPilot

A multi-agent job-application copilot, built step by step to learn **LangGraph**, **LlamaIndex**, **agentic patterns** and **LLM-as-a-judge evals**.

## Roadmap

| Step | What | Concepts | Status |
|---|---|---|---|
| 01 | Weather agent | State, nodes, conditional + fixed edges, the ReAct loop, checkpointing, streaming | ✅ |
| 02 | Human approval | `interrupt`, resuming a paused graph | ⏳ |
| 03 | Parallel tools | Supersteps, reducers, `Send`, max concurrency, retries | ⏳ |
| 04 | Resume + JD retrieval | LlamaIndex ingestion, hybrid retrieval | ⏳ |
| 05 | JobPilot supervisor | Multi-agent supervisor, MCP tools | ⏳ |
| 06 | Evals | DeepEval / RAGAS, judge calibration, bias checks | ⏳ |

## Run it (GitHub Codespaces)

1. Get a free Gemini key at [Google AI Studio](https://aistudio.google.com/apikey) and add it as a Codespaces secret named `GOOGLE_API_KEY` (**Settings → Codespaces → Secrets**).
2. **Code → Codespaces → Create codespace**. Packages install automatically.
3. Run:

```bash
python 01_weather_agent/weather_agent.py
# a specific Gemini model:
MODEL="google_genai:gemini-2.5-flash" python 01_weather_agent/weather_agent.py
```

## 01 · Weather agent

```
START → llm ──(tool call?)──► tools ──► llm … ──(no tool call)──► END
```

- **State**: a list of messages (the shared "notebook"), merged with an *add* reducer.
- **Nodes**: `llm` thinks, `tools` acts.
- **Edges**: a conditional edge after `llm` (plain Python: "is there a tool call?"), and a fixed edge from `tools` back to `llm`, which creates the loop.
- **Checkpointer**: saves state after every step, so the second question remembers the first.
