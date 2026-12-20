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

1. Get a free Groq key at [console.groq.com/keys](https://console.groq.com/keys) and add it as a Codespaces secret named `GROQ_API_KEY` (**Settings → Codespaces → Secrets**).
2. **Code → Codespaces → Create codespace**. Packages install automatically.
3. Run:

```bash
python 01_weather_agent/weather_agent.py
# default model is GPT-OSS 120B on Groq; to use Gemini instead (needs GOOGLE_API_KEY):
MODEL="google_genai:gemini-flash-latest" python 01_weather_agent/weather_agent.py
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
python 03_evals/eval_weather.py
```

The agent runs on **GPT-OSS 120B** and the judge on **Qwen 3.8 27B**, both free on Groq. A judge from a different model family avoids self-preference bias, and Groq's limits are per model, so each gets its own quota.

```bash
# use a different judge:
JUDGE_MODEL="groq:openai/gpt-oss-20b" python 03_evals/eval_weather.py
```

Runs the step-01 agent on a small golden set, then checks it three ways:

| Check | How | Catches |
|---|---|---|
| **Path** | Plain code over the message list | Wrong tool, wrong city, loops / wasted steps |
| **Pointwise judge** | LLM scores each answer 1–5 against a rubric, reasoning before score | Invented facts, vague answers |
| **Judge bias** | Judge compares the answer vs a padded copy, **both orders** | Position bias (pick flips with order), verbosity bias (prefers padding) |

Every LLM call is rate-limited per provider (`AGENT_RPS`, `JUDGE_RPS`) to stay inside free-tier limits, so a full run takes about 5 minutes. The judge's output is capped (`JUDGE_MAX_TOKENS`) and Qwen's thinking is switched off, because Groq's free tier limits output tokens per minute. Results, including the judge's reasoning, go to `03_evals/results.json`.

### Eval log

| Run | Change | Right tool | Mean judge | Position-consistent | Prefers padding |
|---|---|---|---|---|---|
| 1 | Baseline | 88% | 4.00 | 3/3 | 0/3 |
| 2 | Agent system prompt ("tool covers today only") + clearer rubric | **100%** | **5.00** | 3/3 | 0/3 |
| 3 | Harder set (12 cases): typo, Hinglish, two cities, today+tomorrow, vague, prompt injection; reference-guided judge | 100% | 4.92 | 3/3 | 0/3 |

**What run 1 found:**
- **An agent failure:** asked about *next week*, the agent called the today-only tool and presented today's forecast as next week's. The tool's docstring alone wasn't enough; a system prompt fixed it.
- **A judge failure:** the judge missed that error (it gave 3, for the wrong reason) and marked down harmless advice like "take an umbrella" as "unsupported". The rubric was ambiguous. After it was fixed to check the time frame first and allow common-sense advice, the scores matched what a human would give.

**What run 3 found:** the agent handled every hard case, including resisting the injection and asking which city for "Should I go out?". The one 4/5 is a judge subtlety worth noting: asked "Is it going to rain in Bangalore?", the agent answered **"Yes"** at only 40%. That's arguably misleading, but the judge marked it down for leaving out "cloudy" and didn't comment on the "Yes". Judges can be right about the score and wrong about the reason, which is why the next step is calibrating against hand labels.

## Running evals on GitHub (no Codespace needed)

`.github/workflows/eval.yml` runs `03_evals/eval_weather.py` on GitHub's servers whenever agent or eval code changes, or on demand from **Actions → Run evals → Run workflow**. The output is shown on the run page and committed to `03_evals/last_run.txt` and `03_evals/results.json`.

One-time setup: add `GROQ_API_KEY` under **repo Settings → Secrets and variables → Actions → New repository secret**.
