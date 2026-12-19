# JobPilot

A multi-agent job-application copilot, built step by step to learn **LangGraph**, **LlamaIndex**, **agentic patterns** and **LLM-as-a-judge evals**.

## Roadmap

| Step | What | Concepts | Status |
|---|---|---|---|
| 01 | Weather agent | State, nodes, conditional + fixed edges, the ReAct loop, checkpointing, streaming | ✅ |
| 02 | Human approval | `interrupt`, `Command(resume=…)`, `Command(goto=…)` | ✅ |
| 03 | Evals for the agent | Path checks, pointwise LLM judge, position and verbosity bias checks | ✅ |
| 04 | Parallel tools | Supersteps, reducers, `Send`, max concurrency, retries | ⏳ |
| 05 | Resume + JD retrieval | LlamaIndex ingestion, hybrid retrieval | ⏳ |
| 06 | JobPilot supervisor | Multi-agent supervisor, MCP tools | ⏳ |
| 07 | Full evals | DeepEval / RAGAS, judge calibrated against human labels | ⏳ |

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

## 02 · Human approval

```
START → llm ──(tool call?)──► approve ──(yes)──► tools ──► llm … ──► END
                                  └──(no)──► llm (told the user declined)
```

```bash
python 02_human_approval/approval_agent.py
```

- **`interrupt()`** pauses the graph inside the `approve` node. The checkpointer saves the state while it waits, so the pause could last seconds or days.
- **`Command(resume=answer)`** wakes the graph up. The paused node **runs again from its first line**, and this time `interrupt()` returns the answer.
- **`Command(goto=…)`** lets a node pick the next node itself. On "no", the agent adds a message saying the call was declined and goes back to the LLM.

## 03 · Evals

```bash
pip install -r requirements.txt   # adds langchain-groq
python 03_evals/eval_weather.py
```

The agent runs on **Gemini**; the judge runs on **Llama 3.3 70B via Groq** (free key at [console.groq.com/keys](https://console.groq.com/keys), saved as the Codespaces secret `GROQ_API_KEY`). A judge from a different model family avoids self-preference bias, and splitting calls across two free quotas avoids `429` errors.

```bash
# use a different judge:
JUDGE_MODEL="google_genai:gemini-flash-latest" python 03_evals/eval_weather.py
```

Runs the step-01 agent on a small golden set, then checks it three ways:

| Check | How | Catches |
|---|---|---|
| **Path** | Plain code over the message list | Wrong tool, wrong city, loops / wasted steps |
| **Pointwise judge** | LLM scores each answer 1–5 against a rubric, reasoning before score | Invented facts, vague answers |
| **Judge bias** | Judge compares the answer vs a padded copy, **both orders** | Position bias (pick flips with order), verbosity bias (prefers padding) |

Every LLM call is rate-limited per provider (`AGENT_RPS`, `JUDGE_RPS`) to stay inside free-tier limits, so a full run takes a few minutes. Results, including the judge's reasoning, go to `03_evals/results.json`.
