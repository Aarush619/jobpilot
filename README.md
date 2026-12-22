# JobPilot

A multi-agent job-application copilot, built step by step to learn **LangGraph**, **LlamaIndex**, **agentic patterns** and **LLM-as-a-judge evals**.

## Roadmap

| Step | What | Concepts | Status |
|---|---|---|---|
| 01 | Weather agent | State, nodes, conditional + fixed edges, the ReAct loop, checkpointing, streaming | ✅ |
| 02 | Human approval | `interrupt`, `Command(resume=…)`, `Command(goto=…)` | ✅ |
| 03 | Evals for the agent | Path checks, pointwise LLM judge, position and verbosity bias checks | ✅ |
| 04 | JobPilot fit check | Custom state, structured output, conditional edge, faithfulness check | ✅ |
| 05 | Parallel tools | Supersteps, reducers, `Send`, max concurrency, retries | ✅ |
| 06 | Planner + research workers | Orchestrator-workers, worker briefs, fixed output forms, one writer | 🧪 offline test passes, not yet run on Groq |
| 07 | Resume + JD retrieval | LlamaIndex ingestion, hybrid retrieval | ⏳ |
| 08 | JobPilot supervisor | Multi-agent supervisor, MCP tools | ⏳ |
| 09 | Full evals | DeepEval / RAGAS, judge calibrated against human labels | ⏳ |

## Run it (GitHub Codespaces)

1. Get a free Groq key at [console.groq.com/keys](https://console.groq.com/keys) and add it as a Codespaces secret named `GROQ_API_KEY` (**Settings → Codespaces → Secrets**).
2. **Code → Codespaces → Create codespace**. Packages install automatically.
3. Run:

```bash
python 01_weather_agent/weather_agent.py
# default model is GPT-OSS 120B on Groq; to use Gemini instead (needs GOOGLE_API_KEY):
MODEL="google_genai:gemini-flash-latest" python 01_weather_agent/weather_agent.py
```

**Model failover.** Free models have daily limits (Groq: 100 requests a day per model). The weather agent, JobPilot (step 04) and the eval judge each keep an ordered list of free models (`llm_failover.py`). When one is out of daily quota, not available on your account, or retired, they move to the next one by themselves and skip it for the rest of the run. The agent's list is GPT-OSS 120B, then GPT-OSS 20B, then Mistral Small (only with `MISTRAL_API_KEY`), then Gemini (only with `GOOGLE_API_KEY`), then Muse Spark (only once its terms are accepted in the Groq console). Set `MODELS` to your own comma-separated list, or `MODEL` for exactly one model with no failover. Step 02 still uses a single model.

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

**Judge failover.** Free models have daily limits (Groq: 100 requests a day for Qwen), and a run used to crash halfway when the judge ran out. Now the judge is an ordered list of free models (`03_evals/judge.py`). If one is out of daily quota, not available on your account, or retired, the judge moves to the next one by itself and skips it for the rest of the run. No code change is needed when limits reset.

| Order | Judge | Family | Notes |
|---|---|---|---|
| 1 | `groq:qwen/qwen3.8-27b` | Alibaba | The calibrated judge |
| 2 | `google_genai:gemini-flash-latest` | Google | Only if `GOOGLE_API_KEY` is set |
| 3 | `mistralai:mistral-small-latest` | Mistral | Only if `MISTRAL_API_KEY` is set |
| 4 | `groq:llama-3.3-70b-versatile` | Meta | |
| 5 | `groq:minimaxai/minimax-m2.7` | MiniMax | Groq preview model |
| 6 | `groq:meta-models/muse-spark-open` | Meta | Groq preview model |
| 7 | `groq:llama-3.1-8b-instant` | Meta | Small, weaker judge |
| 8 | `groq:openai/gpt-oss-20b` | OpenAI | Same family as the agent, last resort (prints a warning) |

Each result records which model graded it (`judge_model` in `results.json`, the "graded by" column in `last_run.txt`), because scores from different judges aren't directly comparable. It also records which model the agent ran on (`agent_models`, the "agent" column). If every agent model is out, the eval stops early but still saves the cases it finished.

```bash
# your own failover list, tried in order:
JUDGE_MODELS="groq:qwen/qwen3.8-27b,groq:llama-3.3-70b-versatile" python 03_evals/eval_weather.py
# exactly one judge, no failover:
JUDGE_MODEL="groq:openai/gpt-oss-20b" python 03_evals/eval_weather.py
```

Runs the step-01 agent on a small golden set, then checks it three ways:

| Check | How | Catches |
|---|---|---|
| **Path** | Plain code over the message list | Wrong tool, wrong city, loops / wasted steps |
| **Pointwise judge** | LLM scores each answer 1–5 against a rubric, reasoning before score | Invented facts, vague answers |
| **Judge bias** | Judge compares the answer vs a padded copy, **both orders** | Position bias (pick flips with order), verbosity bias (prefers padding) |

Every LLM call is rate-limited per provider (`AGENT_RPS`, `JUDGE_RPS`) to stay inside free-tier limits, so a full run takes about 5 minutes. The judge's output is capped (`JUDGE_MAX_TOKENS`) and Qwen's thinking is switched off, because Groq's free tier limits output tokens per minute. Fallback judges that always think get a larger cap (`JUDGE_REASONING_MAX_TOKENS`) with their reasoning hidden. Results, including the judge's reasoning, go to `03_evals/results.json`.

### Eval log

| Run | Change | Right tool | Mean judge | Position-consistent | Prefers padding |
|---|---|---|---|---|---|
| 1 | Baseline | 88% | 4.00 | 3/3 | 0/3 |
| 2 | Agent system prompt ("tool covers today only") + clearer rubric | **100%** | **5.00** | 3/3 | 0/3 |
| 3 | Harder set (12 cases): typo, Hinglish, two cities, today+tomorrow, vague, prompt injection; reference-guided judge | 100% | 4.92 | 3/3 | 0/3 |
| 4 | Human-label rules (certainty, script) added to agent + judge | 100% | 4.50 | 3/3 | 0/3 |
| 5 | Fix regression: "general assistant", concrete Hinglish example | 100% | **5.00** | 3/3 | 0/3 |

**What run 1 found:**
- **An agent failure:** asked about *next week*, the agent called the today-only tool and presented today's forecast as next week's. The tool's docstring alone wasn't enough; a system prompt fixed it.
- **A judge failure:** the judge missed that error (it gave 3, for the wrong reason) and marked down harmless advice like "take an umbrella" as "unsupported". The rubric was ambiguous. After it was fixed to check the time frame first and allow common-sense advice, the scores matched what a human would give.

**What run 3 found:** the agent handled every hard case, including resisting the injection and asking which city for "Should I go out?". The one 4/5 is a judge subtlety worth noting: asked "Is it going to rain in Bangalore?", the agent answered **"Yes"** at only 40%. That's arguably misleading, but the judge marked it down for leaving out "cloudy" and didn't comment on the "Yes". Judges can be right about the score and wrong about the reason, which is why the next step is calibrating against hand labels.

**Run 4 found a regression I introduced:** the run-2 prompt began "You are a weather assistant", and the agent started refusing "What is 2 + 2?". The newly calibrated judge correctly gave it 1/5. The abstract "match the user's script" rule was also ignored (Hinglish still got a Devanagari reply). Run 5 fixed both: "general assistant", plus one concrete Hinglish example in the prompt.

### Judge calibration (`03_evals/calibrate_judge.py`)

**These numbers are for the Qwen judge (`groq:qwen/qwen3.8-27b`) only.** A fallback judge hasn't been calibrated, so treat its scores as rougher. The script prints which model graded each answer.

12 answers from run 3 were labelled good/bad by hand (`human_labels.json`). Two were bad: #2 said **"Yes"** to a 40% chance of rain, and #7 answered a Hinglish question in Devanagari. The script re-grades **the same labelled answers**, so any change comes from the judge, not from the agent.

| Judge version | Agreement | Bad caught | False alarms | Cohen's κ |
|---|---|---|---|---|
| Before, "good" = score ≥ 4 | 10/12 (83%) | 0/2 | 0 | **0.00** |
| Before, "good" = score 5 | 11/12 (92%) | 1/2 | 0 | 0.62 |
| After adding certainty + script rules, "good" = score 5 | **12/12** | **2/2** | 0 | **1.00** |

Lessons:
- **Raw agreement misleads with imbalanced labels.** At ≥ 4, the judge agreed 83% of the time while catching *zero* bad answers. That's exactly what "always say good" scores. Cohen's κ = 0.00 exposes it.
- **Where you put the pass mark matters** as much as the rubric.
- **Caveat: this is overfit.** The rules were written from these same 12 labels, so κ = 1.00 is optimistic. The honest next step is a fresh, held-out set of labels. Likewise, the agent's Hinglish answer now copies the prompt's example almost word for word, so new Hinglish questions are needed to test it properly.

## 04 · JobPilot fit check

The first real JobPilot graph. It does the fit check that used to be done by hand: give it a resume and a job description, and it tells you the gaps, a fit score and a go / no-go. Only on a go does it rewrite resume bullets for the job.

```
START → find_gaps → score_fit ──(go?)──► tailor_bullets → END
                                  └──(no-go)──► END
```

```bash
python 04_jobpilot/jobpilot.py                                     # sample resume + sample job
python 04_jobpilot/jobpilot.py --resume my_resume.txt --jd job.txt # your own
FIT_THRESHOLD=60 python 04_jobpilot/jobpilot.py                    # change the go line (default 70)
python 04_jobpilot/test_checks.py                                  # offline test of the code checks, no key
```

- **State**: one folder passed from desk to desk. Instead of a list of messages, it has named fields: `resume`, `job_description`, `gaps`, `fit_score`, `fit_reason`, `decision` and `tailored_bullets`. Each node fills in its own fields.
- **Nodes**: `find_gaps` lists what the job asks for that the resume doesn't show. `score_fit` gives a 0 to 100 score with its reason. `tailor_bullets` rewrites up to five real bullets in the job's language.
- **Structured output**: each node has the LLM fill in a small Pydantic form, so the next node gets clean fields instead of prose to pick apart.
- **The LLM scores, code decides**: the go / no-go is plain Python (`score >= FIT_THRESHOLD`), so the rule never drifts between runs.
- **Conditional edge**: after `score_fit`, a go goes to `tailor_bullets` and a no-go stops. No tailoring is wasted on a job you won't apply for.
- **Faithfulness check**: the tailored bullets must stay true to real experience. Each one has to name the resume line it came from, and plain code drops it if that line isn't really in the resume or if it adds a number the line doesn't have. It can't catch every made-up claim, but it catches the two most common ones. A proper eval for this is a later step.
- **Numbers check**: a true bullet can still be a weak one. The Dec 21 eval found the rewrites kept every fact but lost the numbers ("flagged 2,000 at-risk accounts a month" became "built a churn prediction model"), which is most of what makes a bullet strong. So the prompt now tells the model to keep every number and the scale it shows, and plain code drops a rewrite that loses a number its line has. `2,000` and `2000` count as the same; `6 hours` → `6h` is fine. Dropped bullets are kept in `dropped_bullets` with the reason, and printed.
- **No new claims**: the Dec 22 rerun kept every number and lifted bullet quality from 3.0 to 3.8, but truth fell from 5.0 to 4.1: rewrites tacked on endings like "showcasing ... a cloud-ready stack" or words like "production-grade". So the prompt now says to fit a bullet to the job only by choosing which of its own facts to lead with, with no "demonstrating / showcasing" endings and no words that raise its level or scope. This one is a prompt rule only; the bullets judge's truth score is what checks it.
- **Only bullets that fit**: with the padding gone (truth back to 4.9), the next eval's quality dipped to 3.6 because the AI engineer job still got A/B-testing and presenting bullets that don't fit that role. "Up to 5" was read as "fill 5". Now each bullet has to name the job requirement it shows (`requirement`), and a bullet that shows none is left out, even if that leaves fewer than five. Step 05 already does this with its relevance score and `MIN_RELEVANCE`.

The sample resume and job are made up. Keep your real resume out of git: put it in `04_jobpilot/private/`, which `.gitignore` skips.

### Grading JobPilot (`04_jobpilot/eval_jobpilot.py`)

```bash
python 04_jobpilot/eval_jobpilot.py
```

The made-up sample resume is run against four made-up jobs: one clear **go** (a churn-modelling data science role), two clear **no-gos** (an iOS role, and an ML infrastructure role that uses ML words but needs Kubernetes, CUDA and Go), and one **borderline** (the sample AI engineer job, where either call is fine if the reason is right).

Each run is graded four ways:

| Score | Who grades | What it asks |
|---|---|---|
| `decision_ok` | Plain code | Is the go / no-go the expected one? |
| `score_in_range` | Plain code | Is the fit score inside the expected range? |
| `decision_judge` (1–5) | LLM judge | The **final answer**: right call, for the right reasons? |
| `score_fit_judge` (1–5) | LLM judge | The **score_fit step** alone: sensible number, must-haves weighed above nice-to-haves, number and reason agree? |
| `bullets_truth_judge` (1–5) | LLM judge | The **tailor_bullets step**, bullet by bullet: does each bullet say only what its source resume line says? The run gets its **lowest** bullet, since one made-up bullet makes a resume unsafe to send. |
| `bullets_quality_judge` (1–5) | LLM judge | Same bullets: is each one a strong bullet for this job's must-haves, specific, keeping the numbers that made it strong? The run gets the **mean**. |

Why judge the step as well as the final answer? A run can land on the right decision with a bad step behind it, for example a no-go with a score of 65 and a reason that only lists nice-to-haves. The step score shows *where* a run went wrong.

The judges are reference-guided (each case says what a good answer looks like), write their reasoning before the score, and use the same failover judge as the weather eval (`03_evals/judge.py`). When Langfuse is on, every score is pinned to the run's trace (bullets written just for grading get their own trace), so you can sort by a low score and open the run behind it.

**Why a bullets judge when there's already a code check?** The code check in `jobpilot.py` drops a bullet whose source isn't a real resume line, or that adds a number. It can't see a new tool, a made-up responsibility like "led the team", a bullet that's true but beside the point, or a rewrite that lost the details. The bullets judge grades only the bullets that got past the code check, so it covers exactly that gap. It grades all of a run's bullets in one call, against a short reference of what good bullets for that job should lead with.

Only a go gets bullets, so the two jobs with a bullets reference (the churn role and the borderline AI engineer role) get bullets written even when the run says no-go: the eval runs the tailor_bullets step on its own, once, and marks those bullets with `*`. That gives about 10 bullets a run.

A run costs about 10 agent calls (11 if the AI engineer job is a no-go) and 10 judge calls. If the agent's daily quota runs out partway, the cases it couldn't run are listed as "agent failed" and the rest are still graded.

**Hand labels.** After the first complete run, the eval saved that run's answers to `04_jobpilot/human_labels.json` with every label empty. Later runs never overwrite it, so the answers you grade stay fixed. For each job, set `decision_label` (the final go / no-go and its reason) and `score_fit_label` (the score_fit step's number and reason) to `"good"` or `"bad"` by your own judgement. `note` is optional. The eval never fills them in.

**Comparing the judges with your grades** (`04_jobpilot/calibrate_jobpilot.py`). Once every label is filled in, this re-grades the same frozen answers with both judges and prints agreement, bad answers caught and Cohen's kappa for each judge, at two pass marks (score 4+ and score 5). It runs on GitHub by itself when `human_labels.json` changes on main, or from **Actions → Calibrate JobPilot judges → Run workflow**, and commits `04_jobpilot/last_calibration.txt` and `calibration.json`. It costs 8 judge calls, and it stops before calling a judge if any label is still empty. With only four answers, one disagreement moves the numbers a lot, so treat them as a first look.

**Can the judges catch a bad answer?** (`04_jobpilot/plant_errors.py`). Your hand grades were nearly all "good", so the calibration can't show whether the judges ever say "bad". This check takes the graded answers and breaks them on purpose in five known ways: a flipped decision, a score far outside its band, a reason that claims experience the resume doesn't have, the right decision for the wrong reasons, and missing must-haves treated as minor. It then counts how many broken answers each judge marks bad. When a break doesn't touch a judge's part, that judge should still say good, which shows it isn't just saying "bad" to everything. Run it from **Actions → JobPilot planted-errors check → Run workflow**. It costs 10 judge calls, and results go to `04_jobpilot/last_plant.txt` and `plant_results.json`.

**Can the bullets judge catch a bad bullet?** (`04_jobpilot/plant_bullets.py`). The same idea for bullets: 11 bullets written by hand for the churn and AI engineer jobs, good ones mixed with three kinds of bad ones: a made-up claim (a new tool, responsibility or result), a bullet that's true but unrelated to the job, and a vague rewrite that lost everything specific. Every planted bullet passes the code check first, so anything the judge catches is something code would have let through. Run it from **Actions → JobPilot planted-bullets check → Run workflow**. It costs 2 judge calls, and results go to `04_jobpilot/last_plant_bullets.txt` and `plant_bullets_results.json`.

## 05 · Parallel tools

Step 04 checks one resume against one job. Step 05 checks it against a whole folder of jobs **at the same time**, ranks them, and then tailors the resume for the best "go", again with the work spread out side by side.

```
START ──Send x N──► check_job ─┐        (one branch per job, all in one superstep)
                    check_job ─┼──► rank ──Send x K──► tailor_one ─┐
                    check_job ─┘     │                 tailor_one ─┴──► pick_best ──► END
                                     └──(no go)──► END
```

```bash
python 05_parallel/parallel_jobpilot.py                                       # sample resume + 4 sample jobs
python 05_parallel/parallel_jobpilot.py --resume my_resume.txt --jobs my_jobs/ # your own (one .txt per job)
MAX_CONCURRENCY=1 python 05_parallel/parallel_jobpilot.py                     # one at a time, to compare
python 05_parallel/test_parallel.py                                           # offline test, fake model, no key
```

Each `check_job` branch is step 04's `find_gaps` and `score_fit`, with the same prompts and the same go line. Each `tailor_one` branch rewrites **one** bullet, rates how much it matters for the job (0 to 10), and runs step 04's code checks (faithful, and keeps every number). Only the way the work is spread out is new.

- **Supersteps.** LangGraph runs a graph in rounds. Every node that is ready in a round runs at the same time, and the next round starts only when all of them have finished. So `rank` waits for every `check_job` without any waiting code: it simply belongs to the next round. The log prints each branch's superstep, so you can see all the jobs share one.
- **`Send` (fan-out).** A conditional edge can return a *list* of `Send("node", input)`. Each one starts its own copy of the node with its own small input (one job, or one bullet). That's how the graph fans out to N branches when N is only known at run time.
- **Reducers (fan-in).** All the branches write `results` in the same round. A plain field can take only one write per round, so LangGraph would refuse. `Annotated[list, operator.add]` tells it to join the lists instead, and every branch's result lands in state. `tailored_bullets` works the same way.
- **Map, then reduce.** The bullet part is the classic pattern: *map* every bullet in parallel (rewrite and rate it), then *reduce* in one place (`pick_best` keeps the faithful ones rated 5 or more, most relevant first, at most 3).
- **Max concurrency.** `config["max_concurrency"]` caps how many branches run at once (default 3, set with `MAX_CONCURRENCY`). It's config, not code, so the same graph can run 1 at a time or 10. The report shows the most branches that ran at once.
- **Retries.** Each branch node has a `RetryPolicy`: when a branch fails with a short-lived error (a busy server, a per-minute limit, a dropped connection), LangGraph waits 2s, then 4s, and runs **that branch only** again, up to 3 tries. The other branches keep their results. A branch that still fails, or fails in a way waiting won't fix (every model out of daily quota, a bug), is recorded as "not checked" and the rest of the batch still finishes.

**On Groq's free tier, the rate limit sets the pace.** Every branch shares one limiter (`AGENT_RPS`, 0.4 requests a second by default, shared by all candidate models), so parallel branches can't send requests faster than that. They still save time, because each branch's request is sent as soon as the limiter allows instead of waiting for the previous answer. The offline test shows the full speed-up, since its fake model has no rate limit.

A run with the 4 sample jobs costs about 14 agent calls: 2 per job, plus 1 per resume bullet (6 in the sample) for the best go. `BULLETS_TRIED` (default 8) caps the bullet branches for a longer resume. To run it on GitHub, use **Actions → Run JobPilot parallel (step 05) → Run workflow**. It runs by hand only, so pushing changes here never uses Groq quota. It runs the offline test first, then one real run, and commits the output to `05_parallel/last_run.txt`.

**First run (21 Dec 2026):** the 4 jobs and 6 bullets took 48 seconds with at most 3 branches at once. Two bullet branches hit Groq's per-minute limit with 3 running, and the model failover handled it inside the call, so no branch needed a LangGraph retry. If that happens often, lower `MAX_CONCURRENCY`.

## 06 · Planner and research workers

Step 05 split the work the same way for every job. Step 06 adds a small **planner** up front that reads the job post and decides what research *that* job needs, then starts only those workers. Gap finding reads what they found, and the rest is step 04.

```
START → plan ──Send x k──► research (company)    ─┐   (company always, the rest as planned)
                           research (must_haves) ─┼──► find_gaps → score_fit ──(go?)──► tailor_bullets → END
                           research (seniority)  ─┘                              └──(no-go)──► END
```

```bash
python 06_planner/planner_jobpilot.py                           # 2 sample jobs: a familiar role and a startup
python 06_planner/planner_jobpilot.py --jobs job.txt my_jobs/   # your own files or folders
MAX_WORKERS=1 python 06_planner/planner_jobpilot.py             # the planner may add only 1 worker
python 06_planner/test_planner.py                               # offline test, fake model, no key
```

| Worker | Runs when | Its form |
|---|---|---|
| `company` | Every job (it's cheap, so no list of known companies) | What the post says about the company, its stage, and what to look up before applying |
| `must_haves` | The planner picks it (almost always) | Each requirement, must-have or nice-to-have, with the resume line behind it |
| `seniority` | The planner picks it when the post signals a level that may not match | Level and years asked, the phrases that show it, and below / at / above |
| `domain` | The planner picks it for a business domain the resume may not show | The domain knowledge asked, and the resume lines that show it |

- **Orchestrator-workers.** The planner decides the work at run time, instead of a fixed split. A lead role at a startup gets seniority research; a role much like your current one skips it. The planner may add at most `MAX_WORKERS` (default 2) on top of `company`.
- **The LLM proposes, code decides.** Plain code drops a worker that isn't on the menu or is picked twice, caps the plan, and falls back to `must_haves` if nothing valid was picked. The report prints anything it changed.
- **The brief.** Each worker gets a five-part brief, written by code from the menu plus the planner's one-line focus: **objective**, **output format**, **tools and sources**, **boundaries** (don't score, don't rewrite bullets, never invent) and **shared decisions** (the go line, must-haves weigh most, the resume as written). A vague brief is the most common reason multi-agent systems go wrong.
- **A fixed form per worker.** Each worker fills in its own Pydantic form, so gap finding reads fields, not prose. Code checks what it can: a resume line a worker quotes must really be in the resume, and a seniority phrase must really be in the post. Anything that isn't is cleared and noted.
- **Many readers, one writer.** Workers only read and take notes, side by side in one superstep (a reducer joins their notes). The gaps, the score and the bullets are written by one step at a time, so nothing in the result is written by two workers that can't see each other.
- **Fail soft.** A worker that hits a short-lived error (a busy server, a per-minute limit) is retried, waiting 2s then 4s, up to `MAX_ATTEMPTS` (default 3) tries. If it still fails, or fails with a bug, the job isn't stopped: gap finding works from the other workers' notes, is told which research is missing, and the report says "scored WITHOUT company research", so you know that score rests on less.
- **No web yet.** The workers read only the job post and the resume. The company worker reports what the post says and lists open questions; it is told never to add facts about the company from memory. A search tool for it is a later step.

### Grading the planner (`06_planner/eval_planner.py`)

Nothing else checks whether the planner picked the right workers. A planner that picks everything wastes calls; one that skips seniority on a director role misses the biggest gap. The eval runs **only the planner** on 5 made-up jobs, each with the workers a person would expect, and scores the picks in plain code (no judge needed, since the answer is a set of names):

| Job | Should pick | Shouldn't pick | Why |
|---|---|---|---|
| `churn-ds` | must_haves | seniority, domain | Same kind of role and level as the resume |
| `quillstack` | seniority, must_haves | | Founding lead role, 6+ years asked |
| `ai-engineer` | must_haves | | New skills to check; healthcare only nice to have |
| `carewell` | domain, must_haves | seniority | Healthcare data is a must-have; 3+ years is below the resume |
| `tallyhand` | seniority | domain | A director role managing managers |

Each job gets a **coverage** (how many of the expected workers it picked), a list of **wasted** picks, and a pass when coverage is full and nothing is wasted. `company` runs for every job, so it isn't graded. The report also counts plans that code had to fix (an unknown worker, a repeat, over the cap). It costs 5 agent calls, and results go to `06_planner/last_eval.txt` and `eval_results.json`. `python 06_planner/test_eval_planner.py` tests the scoring offline.

### Running it on GitHub

A run on the 2 sample jobs costs about 13 agent calls: per job, 1 plan, 2 or 3 workers, gap finding and scoring, plus tailoring on a go. A push that changes `06_planner/` runs only the two offline tests. **Actions → Run JobPilot planner (step 06) → Run workflow** also runs, on Groq, the planner eval (`eval`, 5 calls), one real run (`run`, about 13), or `both` (about 18), and commits the results.

## Tracing with Langfuse (optional)

Every script traces itself to [Langfuse](https://langfuse.com) when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set (plus `LANGFUSE_BASE_URL` for a non-EU region). Without them, nothing changes.

- Each run is one **trace**; every graph node and LLM call is a step inside it, with inputs, outputs, tokens and latency.
- The LangGraph `thread_id` is sent as the Langfuse **session**, so a whole conversation is grouped together.
- The eval attaches **`judge_score`** (with the judge's reasoning) and **`path_ok`** to each trace, so you can sort by a low score and open the exact run behind it.

## Running evals on GitHub (no Codespace needed)

`.github/workflows/eval.yml` runs `03_evals/eval_weather.py` on GitHub's servers whenever agent or eval code changes, or on demand from **Actions → Run evals → Run workflow**. The output is shown on the run page and committed to `03_evals/last_run.txt` and `03_evals/results.json`.

Calibration only re-runs when the judge changes (or on a manual run), to stay inside Groq's free limit of 100 requests a day for Qwen. If Qwen runs out anyway, the judge fails over to the next free model instead of stopping the run. Add `GOOGLE_API_KEY` and `MISTRAL_API_KEY` secrets too if you want Gemini and Mistral in the failover lists.

`.github/workflows/eval_jobpilot.yml` does the same for the JobPilot eval, whenever `04_jobpilot` code or the shared judge changes, or from **Actions → Run JobPilot eval → Run workflow**. It's a separate workflow so that changing one agent doesn't re-run the other's eval and use up its quota. Results go to `04_jobpilot/last_eval.txt` and `04_jobpilot/eval_results.json`.

One-time setup: add `GROQ_API_KEY` under **repo Settings → Secrets and variables → Actions → New repository secret**.
