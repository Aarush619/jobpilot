"""
Step 5: parallel tools. Check one resume against several jobs at the same time.

Step 04 checks one resume against one job. Here we hand JobPilot a whole folder of
jobs. It checks every job side by side and ranks them. Then, for the best "go", it
rewrites every resume bullet side by side (one bullet per branch) and keeps the best few.

The graph:

    START ──Send x N──► check_job ─┐        (one branch per job, all in one superstep)
                        check_job ─┼──► rank ──Send x K──► tailor_one ─┐
                        check_job ─┘     │                 tailor_one ─┴──► pick_best ──► END
                                         └──(no go)──► END

New ideas in this step:
- Supersteps: LangGraph runs a graph in rounds. Every node that is ready in a round
  runs at the same time, and the next round starts only when all of them finish.
  So `rank` waits for every `check_job` branch without any extra code.
- Send: a conditional edge can return a LIST of Send("node", input). Each Send starts
  one copy of the node with its own small input. That's how one node fans out into
  N branches when N is only known at run time (here: how many job files you have).
- Reducers: N branches all write `results` in the same round. A plain field would
  keep only one of them. `Annotated[list, operator.add]` tells LangGraph to join the
  lists instead, so every branch's result ends up in state.
- max_concurrency: a cap on how many branches run at once (config, not code). Free
  APIs allow only a few requests a minute, so you rarely want all N at once.
- Retries: a RetryPolicy on a node makes LangGraph wait and run THAT branch again when
  it fails with a short-lived error. The other branches keep their results. A branch
  that still fails after the last try is recorded as an error instead of stopping the
  whole batch.

The nodes reuse step 04's find_gaps and score_fit (same prompts, same go line), its
keep-the-numbers and no-new-claims rules and its code checks (faithful, and keeps every number), so the only
new thing here is how the work is spread out.

Run:   python 05_parallel/parallel_jobpilot.py                       # sample resume + 4 sample jobs
Yours: python 05_parallel/parallel_jobpilot.py --resume my_resume.txt --jobs my_jobs/
Cap:   MAX_CONCURRENCY=1 python 05_parallel/parallel_jobpilot.py     # one at a time, to compare
Needs: GROQ_API_KEY (free at console.groq.com/keys)
Cost:  2 calls per job, plus 1 per resume bullet for the best go (samples: 8 + 6 = 14 calls)
"""

import argparse
import importlib.util
import operator
import os
import threading
import time
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, Send
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
ROOT = HERE.parent


def load(name, path):
    """Folder names start with a digit, so no plain import."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Step 04's JobPilot: its model (with failover), its nodes and its faithfulness check.
jp = load("jobpilot", ROOT / "04_jobpilot" / "jobpilot.py")
llm_failover = jp.llm_failover

MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "3"))  # branches running at once
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))        # tries per branch, the first included
BULLETS_TRIED = int(os.getenv("BULLETS_TRIED", "8"))      # resume bullets tailored (one branch each)
MAX_BULLETS = int(os.getenv("MAX_BULLETS", "3"))          # best bullets kept for the best job
MIN_RELEVANCE = int(os.getenv("MIN_RELEVANCE", "5"))      # 0-10: below this, a bullet isn't shown


# ---------- 1. The state, with reducers ----------
class BatchState(TypedDict, total=False):
    resume: str
    jobs: list[dict]  # [{"id": "churn-ds", "text": "..."}]
    # Many branches write these two fields in the same superstep. operator.add joins
    # their lists. Without it, LangGraph would raise an error (two writes to one field).
    results: Annotated[list[dict], operator.add]
    tailored_bullets: Annotated[list[dict], operator.add]
    best_bullets: list[dict]  # the few tailored bullets worth using
    ranking: list[str]   # job ids, best fit first
    best_job: str | None  # the highest-scoring "go", if any


# What each branch gets. A Send carries its own small input, not the whole state.
class JobTask(TypedDict):
    resume: str
    job: dict


class BulletTask(TypedDict):
    resume: str
    job_description: str
    bullet: str
    index: int


# ---------- 2. Which errors are worth a retry ----------
def all_models_out() -> bool:
    return all(m in jp.model.dead for m in jp.model.models)


def is_transient(err: Exception) -> bool:
    """True for errors that may go away if we wait a little: a busy server, a per-minute
    limit, a dropped connection. False for errors that won't: every model out of daily
    quota, or a bug in our code."""
    if isinstance(err, llm_failover.AllModelsUnavailable):
        return not all_models_out()  # some models were only busy for this call
    if isinstance(err, (ConnectionError, TimeoutError)):
        return True
    return llm_failover.classify(err) == "skip"


# LangGraph waits 2s, then 4s, ... (plus a little random jitter) between tries.
RETRY = RetryPolicy(max_attempts=MAX_ATTEMPTS, initial_interval=2.0, retry_on=is_transient)


# ---------- 3. A small log that shows the branches overlapping ----------
_T0 = time.monotonic()
_running = 0
_peak = 0
_lock = threading.Lock()
_print_lock = threading.Lock()


def log(text: str):
    with _print_lock:  # one line at a time, so lines from parallel branches don't mix
        print(f"[{time.monotonic() - _T0:6.1f}s] {text}", flush=True)


class _Running:
    """Counts how many branches are running right now (to show max_concurrency at work)."""

    def __enter__(self):
        global _running, _peak
        with _lock:
            _running += 1
            _peak = max(_peak, _running)
            return _running

    def __exit__(self, *exc):
        global _running
        with _lock:
            _running -= 1


def _where(config: RunnableConfig, runtime: Runtime) -> str:
    step = (config.get("metadata") or {}).get("langgraph_step", "?")
    info = getattr(runtime, "execution_info", None)
    attempt = getattr(info, "node_attempt", 1)
    return f"superstep {step}, try {attempt}/{MAX_ATTEMPTS}"


def _attempt(runtime: Runtime) -> int:
    info = getattr(runtime, "execution_info", None)
    return getattr(info, "node_attempt", MAX_ATTEMPTS)  # unknown: treat as the last try


def _short(err: Exception) -> str:
    return f"{type(err).__name__}: {str(err).splitlines()[0][:200] if str(err) else ''}"


# ---------- 4. Fan out: one Send per job ----------
def fan_out_jobs(state: BatchState):
    """A conditional edge that returns a list of Sends starts one branch per item."""
    return [Send("check_job", {"resume": state["resume"], "job": job}) for job in state["jobs"]]


# ---------- 5. One branch: step 04's fit check for one job ----------
def check_job(task: JobTask, config: RunnableConfig, runtime: Runtime):
    job = task["job"]
    with _Running() as now:
        log(f"{job['id']}: started ({_where(config, runtime)}, {now} running)")
        start = time.monotonic()
        try:
            one = {"resume": task["resume"], "job_description": job["text"]}
            one.update(jp.find_gaps(one))
            one.update(jp.score_fit(one))
        except Exception as err:  # noqa: BLE001 - sorted out just below
            if is_transient(err) and _attempt(runtime) < MAX_ATTEMPTS:
                log(f"{job['id']}: failed ({_short(err)}). LangGraph will retry this branch.")
                raise  # the RetryPolicy waits, then runs this branch again
            log(f"{job['id']}: gave up ({_short(err)})")
            return {"results": [{"id": job["id"], "error": _short(err)}]}
        log(f"{job['id']}: done in {time.monotonic() - start:.1f}s, "
            f"score {one['fit_score']} -> {one['decision']}")
    return {"results": [{
        "id": job["id"],
        "fit_score": one["fit_score"],
        "decision": one["decision"],
        "fit_reason": one["fit_reason"],
        "gaps": one["gaps"],
    }]}


# ---------- 6. Fan in: rank every result ----------
def rank(state: BatchState):
    """Runs once, in the superstep after the last check_job finishes."""
    done = sorted((r for r in state["results"] if "error" not in r),
                  key=lambda r: r["fit_score"], reverse=True)
    best = next((r["id"] for r in done if r["decision"] == "go"), None)
    log(f"rank: {len(done)} of {len(state['results'])} jobs checked, best go: {best or 'none'}")
    return {"ranking": [r["id"] for r in done], "best_job": best}


# ---------- 7. Fan out again: one Send per resume bullet, for the best go ----------
def resume_bullets(resume: str) -> list[str]:
    return [line.strip()[2:].strip() for line in resume.splitlines() if line.strip().startswith("- ")]


def fan_out_bullets(state: BatchState):
    if not state.get("best_job"):
        return END  # no go anywhere: nothing to tailor
    job_text = next(j["text"] for j in state["jobs"] if j["id"] == state["best_job"])
    bullets = resume_bullets(state["resume"])[:BULLETS_TRIED]
    return [Send("tailor_one", {"resume": state["resume"], "job_description": job_text,
                                "bullet": b, "index": i})
            for i, b in enumerate(bullets)] or END


class OneBullet(BaseModel):
    tailored: str = Field(description="The rewritten bullet, using only facts from the original "
                          "and keeping every number in it.")
    relevance: int = Field(ge=0, le=10, description="How much this bullet matters for this job, "
                           "0 (not at all) to 10 (it shows a must-have).")


def tailor_one(task: BulletTask, config: RunnableConfig, runtime: Runtime):
    """One branch per bullet: rewrite ONE bullet and rate how much it matters to the job,
    then run step 04's code checks on it (faithful, and keeps every number)."""
    name = f"bullet {task['index'] + 1}"
    with _Running() as now:
        log(f"{name}: started ({_where(config, runtime)}, {now} running)")
        prompt = (
            "Rewrite this one resume bullet so it speaks to the job below, and rate how much "
            "it matters for the job. Use ONLY facts in the bullet. Never add a tool, number, "
            "result or responsibility it doesn't state. Rewording and reordering is fine. "
            f"{jp.KEEP_NUMBERS_RULE} {jp.NO_NEW_CLAIMS_RULE}\n\n"
            f"BULLET:\n{task['bullet']}\n\nJOB DESCRIPTION:\n{task['job_description']}"
        )
        try:
            result = jp.model.with_structured_output(OneBullet).invoke(prompt)
        except Exception as err:  # noqa: BLE001
            if is_transient(err) and _attempt(runtime) < MAX_ATTEMPTS:
                log(f"{name}: failed ({_short(err)}). LangGraph will retry this branch.")
                raise
            log(f"{name}: gave up ({_short(err)})")
            return {"tailored_bullets": [{"index": task["index"], "source": task["bullet"],
                                          "error": _short(err)}]}
    problem = jp.check_bullet(task["bullet"], result.tailored, task["resume"])
    log(f"{name}: done, relevance {result.relevance}/10"
        f"{f', dropped: {problem}' if problem else ''}")
    return {"tailored_bullets": [{"index": task["index"], "source": task["bullet"],
                                  "tailored": result.tailored, "relevance": result.relevance,
                                  "kept": problem is None, "problem": problem}]}


# ---------- 8. Fan in again: keep the best few ----------
def pick_best(state: BatchState):
    """Map, then reduce: every bullet was tailored in parallel; plain code keeps the
    faithful ones that matter most to the job."""
    good = [b for b in state["tailored_bullets"]
            if b.get("kept") and b["relevance"] >= MIN_RELEVANCE]
    good.sort(key=lambda b: (-b["relevance"], b["index"]))
    log(f"pick_best: {len(good)} of {len(state['tailored_bullets'])} bullets usable, "
        f"keeping {min(len(good), MAX_BULLETS)}")
    return {"best_bullets": good[:MAX_BULLETS]}


# ---------- 9. Wire up the graph ----------
builder = StateGraph(BatchState)
builder.add_node("check_job", check_job, retry_policy=RETRY)
builder.add_node("rank", rank)
builder.add_node("tailor_one", tailor_one, retry_policy=RETRY)
builder.add_node("pick_best", pick_best)

builder.add_conditional_edges(START, fan_out_jobs, ["check_job"])
builder.add_edge("check_job", "rank")  # rank runs once, after ALL check_job branches
builder.add_conditional_edges("rank", fan_out_bullets, ["tailor_one", END])
builder.add_edge("tailor_one", "pick_best")  # pick_best runs once, after ALL bullets
builder.add_edge("pick_best", END)

graph = builder.compile()


# ---------- 10. Run it ----------
def load_jobs(folder: Path) -> list[dict]:
    jobs = [{"id": p.stem, "text": p.read_text()} for p in sorted(folder.glob("*.txt"))]
    if not jobs:
        raise SystemExit(f"No .txt job descriptions in {folder}")
    return jobs


def check_jobs(resume: str, jobs: list[dict], max_concurrency: int = MAX_CONCURRENCY,
               thread_id: str = "jobpilot-parallel") -> BatchState:
    global _T0, _peak
    config, _ = jp.run_config(thread_id, tags=["step-05"])
    config["max_concurrency"] = max_concurrency  # the cap is config, not code
    _T0, _peak = time.monotonic(), 0
    log(f"checking {len(jobs)} jobs, at most {max_concurrency} at once")
    state = graph.invoke({"resume": resume, "jobs": jobs}, config)
    state["seconds"] = round(time.monotonic() - _T0, 1)
    state["peak_running"] = _peak
    return state


def print_report(state: BatchState):
    print(f"\n=== RANKING ({state['seconds']}s, at most {state['peak_running']} branches at once)")
    by_id = {r["id"]: r for r in state["results"]}
    for n, job_id in enumerate(state["ranking"], 1):
        r = by_id[job_id]
        print(f"{n}. {job_id}: {r['fit_score']}/100 -> {r['decision'].upper()}")
        print(f"   {r['fit_reason']}")
    for r in state["results"]:
        if "error" in r:
            print(f"-  {r['id']}: not checked ({r['error']})")

    if not state.get("best_job"):
        print(f"\nNo job reached the go line ({jp.FIT_THRESHOLD}), so no bullets were tailored.")
        return
    print(f"\n=== TAILORED BULLETS for {state['best_job']} (best {MAX_BULLETS}, most relevant first)")
    for b in state.get("best_bullets") or []:
        print(f"- {b['tailored']}  [relevance {b['relevance']}/10]\n    (from: {b['source']})")
    if not state.get("best_bullets"):
        print("(none was both faithful and relevant enough)")
    tried = state.get("tailored_bullets") or []
    dropped = [b for b in tried if not b.get("kept")]
    if dropped:
        print(f"{len(dropped)} of {len(tried)} bullets were dropped:")
        for b in dropped:
            print(f"  - bullet {b['index'] + 1}: {b.get('problem') or b.get('error')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JobPilot: one resume, many jobs, in parallel")
    parser.add_argument("--resume", default=ROOT / "04_jobpilot" / "sample_resume.txt", type=Path)
    parser.add_argument("--jobs", default=HERE / "sample_jobs", type=Path,
                        help="folder of job descriptions, one .txt file per job")
    args = parser.parse_args()

    result = check_jobs(args.resume.read_text(), load_jobs(args.jobs))
    print_report(result)
    jp.flush_traces()
