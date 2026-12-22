"""
Step 6: a planner (orchestrator) that decides what research each job needs.

Step 05 split the work in a FIXED way: every job got the same two checks. Here a small
planner reads the job post first and decides which research workers that job needs.
Company research is cheap, so it runs for every job. The planner spends its effort on
the rest: a lead role at a startup gets a seniority worker, a role much like the one on your
resume skips it, and a healthcare job gets a domain worker. Then gap finding reads what the
workers found, and the rest is step 04 as before.

The graph (for one job):

    START → plan ──Send x k──► research (company)    ─┐   (company always, the rest as planned)
                               research (must_haves) ─┼──► find_gaps → score_fit ──(go?)──► tailor_bullets → END
                               research (seniority)  ─┘                              └──(no-go)──► END

New ideas in this step:
- Orchestrator-workers: the planner decides the work at run time, instead of a fixed
  split. It picks from a small menu of workers, at most MAX_WORKERS of them per job, on top
  of the company worker that always runs.
- The brief: the planner's choice turns into a five-part brief for each worker:
  objective, output format, tools and sources, boundaries, and shared decisions.
  A vague brief is the most common reason multi-agent systems go wrong.
- A fixed form per worker: each worker fills in its own Pydantic form, so gap finding
  reads clean fields, not prose. Plain code checks what it can (a quoted resume line must
  really be in the resume, a quoted phrase must really be in the job post).
- Many readers, one writer: workers only read and take notes. Everything that changes
  the result (the gaps, the score, the bullets) is written by one step at a time.
- Fail soft: a worker that hits a short-lived error is retried (as in step 05). If it still
  fails, the job carries on without it: gap finding uses what the other workers found, and
  the result says which research is missing, so you know that score rests on less.

The workers have no tools and no web access yet: they read only the job post and the
resume. So the company worker reports what the post itself says about the company and lists
what to look up before applying. It never makes up facts about the company. A search tool
for it is a later step.

Run:   python 06_planner/planner_jobpilot.py                    # 2 sample jobs (one familiar, one startup)
Yours: python 06_planner/planner_jobpilot.py --jobs job1.txt my_jobs/ --resume my_resume.txt
Cap:   MAX_WORKERS=1 python 06_planner/planner_jobpilot.py      # planner picks at most 1, plus company
Test:  python 06_planner/test_planner.py                        # offline, fake model, no key
Needs: GROQ_API_KEY (free at console.groq.com/keys)
Cost:  per job, 1 plan + 1 per worker (2 to 3) + 2 (gaps, score), +1 on a go (samples: about 13 calls)
"""

import argparse
import importlib.util
import json
import operator
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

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


# Step 04's JobPilot: its model (with failover), score_fit, tailor_bullets and code checks.
# Always call jp.model at run time (not a copy), so the offline test can swap in a fake.
jp = load("jobpilot", ROOT / "04_jobpilot" / "jobpilot.py")
llm_failover = jp.llm_failover

MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))          # workers the planner may add per job (company always runs)
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "3"))  # workers running at once
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))        # tries per worker, the first included


# ---------- 1. Each worker's fixed form (its output schema) ----------
class Requirement(BaseModel):
    text: str = Field(description="One requirement from the job post, in a few words.")
    kind: Literal["must-have", "nice-to-have"]
    evidence: str = Field(description="The resume line that shows it, copied word for word. "
                          "Empty if the resume doesn't show it.")


class MustHaves(BaseModel):
    requirements: list[Requirement]


class Seniority(BaseModel):
    level_asked: Literal["junior", "mid", "senior", "lead", "unclear"]
    years_asked: int | None = Field(description="Years of experience the post asks for, or null.")
    signals: list[str] = Field(description="Phrases from the job post that show the level, "
                               "copied word for word (e.g. 'mentor the engineers').")
    resume_years: int | None = Field(description="Years of experience the resume shows, or null.")
    verdict: Literal["below", "at", "above", "unclear"] = Field(
        description="The resume's level compared with the level asked.")


class CompanySignals(BaseModel):
    post_says: list[str] = Field(description="Facts about the company that the post itself "
                                 "states (product, customers, team size, stage, location).")
    stage: Literal["startup", "scale-up", "large company", "unclear"]
    open_questions: list[str] = Field(description="What to look up about the company before "
                                      "applying, because the post doesn't say.")


class DomainFit(BaseModel):
    domain: str = Field(description="The business domain, e.g. healthcare or telecom.")
    domain_asks: list[str] = Field(description="Domain knowledge the post asks for.")
    resume_evidence: list[str] = Field(description="Resume lines that show that domain, copied "
                                       "word for word. Empty if none.")
    covered: Literal["yes", "partly", "no"]


# ---------- 2. The menu the planner picks from, with each worker's brief ----------
# The planner chooses WHICH workers and adds a one-line focus for this job. Everything else
# in a brief is fixed here, so every worker gets all five parts, every time.
WORKERS = {
    "must_haves": {
        "when": "Almost every job: sort its requirements into must-haves and nice-to-haves and "
                "find the resume line behind each. Skip only for a post with no clear requirements.",
        "objective": "Sort the job's requirements into must-haves and nice-to-haves, and for "
                     "each one find the resume line that shows it, if any.",
        "schema": MustHaves,
        "format": "One entry per requirement. `evidence` is a resume line copied word for word, "
                  "or empty. Code will clear any evidence that isn't really in the resume.",
        "boundaries": "Don't list requirements the post doesn't state.",
    },
    "seniority": {
        "when": "The post signals a level (senior, lead, founding, years asked, mentoring, "
                "owning decisions) that may not match the resume. Skip when the role is about "
                "the same level as the resume's current one.",
        "objective": "Work out the level the job asks for and compare it with the level the "
                     "resume shows.",
        "schema": Seniority,
        "format": "`signals` are phrases copied word for word from the job post. Code drops "
                  "any phrase that isn't really in it.",
        "boundaries": "Judge only level and years, not skills.",
    },
    "company": {
        "always": True,  # cheap, and a wrong guess about the company is costly, so no choice here
        "when": "Every job.",
        "objective": "Report what the job post says about the company, and what to find out "
                     "about it before applying.",
        "schema": CompanySignals,
        "format": "`post_says` holds only facts the post states. Everything you'd want to "
                  "know but the post doesn't say goes in `open_questions`.",
        "boundaries": "You can't look anything up. Never add a fact about the company from "
                      "memory, not even a well-known one.",
    },
    "domain": {
        "when": "The job is in a business domain (healthcare, finance, telecom...) that the "
                "post asks knowledge of, and the resume may not show it.",
        "objective": "Find what domain knowledge the job asks for, and whether the resume shows it.",
        "schema": DomainFit,
        "format": "`resume_evidence` lines are copied word for word from the resume. Code drops "
                  "any line that isn't really in it.",
        "boundaries": "Judge only the business domain, not tools or level.",
    },
}

ALWAYS = [{"worker": name, "why": "runs for every job", "focus": "what the post says about the company"}
          for name, spec in WORKERS.items() if spec.get("always")]
CHOICES = [name for name, spec in WORKERS.items() if not spec.get("always")]  # what the planner picks from
DEFAULT_PLAN = [{"worker": "must_haves", "why": "fallback: the planner chose no valid worker",
                 "focus": "the core requirements"}]


def worker_brief(worker: str, focus: str, job_description: str, resume: str) -> str:
    """The five-part brief one worker gets. Written by code from the menu and the plan."""
    spec = WORKERS[worker]
    return (
        f"You are the `{worker}` research worker in JobPilot. A planner read this job post and "
        "decided it needs your research.\n\n"
        f"OBJECTIVE\n{spec['objective']}\nFocus for this job (from the planner): {focus}\n\n"
        f"OUTPUT FORMAT\nFill in the {spec['schema'].__name__} form. {spec['format']}\n\n"
        "TOOLS AND SOURCES\nYou have no tools and no web access. Use ONLY the job post and the "
        "resume below.\n\n"
        f"BOUNDARIES\n{spec['boundaries']} Don't score the fit, decide go or no-go, or rewrite "
        "resume bullets: other steps do that. Never invent a fact. When the sources don't say, "
        "write 'unclear', use null, or leave the list empty.\n\n"
        "SHARED DECISIONS\n"
        f"- JobPilot says go at a fit score of {jp.FIT_THRESHOLD}/100, and must-haves weigh far "
        "more than nice-to-haves.\n"
        "- The candidate is the resume as written. Experience it doesn't show doesn't count.\n"
        "- Copy resume lines and job post phrases word for word when you point to them.\n\n"
        f"JOB POST:\n{job_description}\n\nRESUME:\n{resume}"
    )


# ---------- 3. The planner's form, and the plain-code rules on it ----------
class WorkerPick(BaseModel):
    worker: str = Field(description=f"One of: {', '.join(CHOICES)}")
    why: str = Field(description="One sentence: why this job needs this worker.")
    focus: str = Field(description="One line: what this worker should look at for this job.")


class Plan(BaseModel):
    reasoning: str = Field(description="Two or three sentences on what this job needs, "
                           "written before the picks.")
    picks: list[WorkerPick] = Field(description=f"The workers to start, at most {MAX_WORKERS}, "
                                    "most useful first.")


def check_plan(picks: list[dict], max_workers: int | None = None) -> tuple[list[dict], list[str]]:
    """The LLM proposes, code decides: unknown workers and repeats are dropped, the picks
    are capped at max_workers, an empty pick falls back to must_haves, and the workers that
    always run (company) go first. Returns (plan, notes on anything that was changed)."""
    cap = MAX_WORKERS if max_workers is None else max_workers
    plan, notes, seen = [], [], set()
    for p in picks:
        name = p["worker"].strip().lower()
        if name in WORKERS and WORKERS[name].get("always"):
            notes.append(f"'{name}' always runs, so the pick wasn't needed")
        elif name not in WORKERS:
            notes.append(f"dropped unknown worker '{p['worker']}'")
        elif name in seen:
            notes.append(f"dropped repeat of '{name}'")
        elif len(plan) >= cap:
            notes.append(f"dropped '{name}' (cap of {cap} workers)")
        else:
            seen.add(name)
            plan.append({**p, "worker": name})
    if not plan:
        notes.append("no valid worker chosen, so must_haves runs")
        plan = [dict(p) for p in DEFAULT_PLAN]
    return [dict(p) for p in ALWAYS] + plan, notes


# ---------- 4. The state ----------
class PlannedState(TypedDict, total=False):
    resume: str
    job_description: str
    plan: list[dict]          # [{"worker", "why", "focus"}], after check_plan
    plan_reasoning: str
    plan_notes: list[str]     # what check_plan changed, if anything
    # Workers run in the same superstep and all write here. operator.add joins their lists.
    research: Annotated[list[dict], operator.add]
    missing_research: list[str]  # workers that failed for good: the score rests on less
    # The rest is written by one step at a time, as in step 04.
    gaps: list[str]
    fit_score: int
    fit_reason: str
    decision: Literal["go", "no-go"]
    tailored_bullets: list[dict]
    dropped_bullets: list[dict]


class WorkerTask(TypedDict):
    worker: str
    focus: str
    job_description: str
    resume: str


# ---------- 5. Retries and a small log (as in step 05) ----------
def is_transient(err: Exception) -> bool:
    """Worth a retry: a busy server, a per-minute limit, a dropped connection."""
    if isinstance(err, llm_failover.AllModelsUnavailable):
        return not all(m in jp.model.dead for m in jp.model.models)
    if isinstance(err, (ConnectionError, TimeoutError)):
        return True
    return llm_failover.classify(err) == "skip"


RETRY = RetryPolicy(max_attempts=MAX_ATTEMPTS, initial_interval=2.0, retry_on=is_transient)

_T0 = time.monotonic()
_running = _peak = 0
_lock = threading.Lock()


def log(text: str):
    with _lock:
        print(f"[{time.monotonic() - _T0:6.1f}s] {text}", flush=True)


def _attempt(runtime: Runtime) -> int:
    info = getattr(runtime, "execution_info", None)
    return getattr(info, "node_attempt", MAX_ATTEMPTS)  # unknown: treat as the last try


def _short(err: Exception) -> str:
    return f"{type(err).__name__}: {str(err).splitlines()[0][:200] if str(err) else ''}"


# ---------- 6. The planner node ----------
def plan(state: PlannedState):
    menu = "\n".join(f"- {name}: {WORKERS[name]['when']}" for name in CHOICES)
    prompt = (
        "You plan the research for one job application. Read the job post and the resume, "
        "then choose which research workers this job needs, at most "
        f"{MAX_WORKERS}. A company worker already runs for every job, so don't pick it. Choose "
        "only workers whose answer isn't already plain from the post and the resume: each "
        "one costs a model call. For each, say why and give a one-line focus.\n\n"
        f"WORKERS:\n{menu}\n\n"
        f"JOB POST:\n{state['job_description']}\n\nRESUME:\n{state['resume']}"
    )
    result = jp.model.with_structured_output(Plan).invoke(prompt)
    chosen, notes = check_plan([p.model_dump() for p in result.picks])
    log(f"plan: {', '.join(p['worker'] for p in chosen)}"
        f"{' (' + '; '.join(notes) + ')' if notes else ''}")
    return {"plan": chosen, "plan_reasoning": result.reasoning, "plan_notes": notes}


def fan_out_workers(state: PlannedState):
    """One Send per chosen worker. Each gets its own small input, not the whole state."""
    return [Send("research", {"worker": p["worker"], "focus": p["focus"],
                              "job_description": state["job_description"],
                              "resume": state["resume"]})
            for p in state["plan"]]


# ---------- 7. The worker node, and the code checks on what it returns ----------
def _in(snippet: str, text: str) -> bool:
    return bool(snippet.strip()) and jp._norm(snippet) in jp._norm(text)


def check_findings(worker: str, findings: dict, job_description: str, resume: str) -> list[str]:
    """Plain code checks on a worker's form. Fixes findings in place, returns what it fixed."""
    fixed = []
    if worker == "must_haves":
        for r in findings["requirements"]:
            if r["evidence"] and not _in(r["evidence"], resume):
                fixed.append(f"cleared evidence not in the resume: {r['evidence'][:60]}")
                r["evidence"] = ""
    elif worker == "seniority":
        keep = [s for s in findings["signals"] if _in(s, job_description)]
        fixed += [f"dropped signal not in the post: {s[:60]}" for s in findings["signals"] if s not in keep]
        findings["signals"] = keep
    elif worker == "domain":
        keep = [line for line in findings["resume_evidence"] if _in(line, resume)]
        fixed += [f"dropped evidence not in the resume: {line[:60]}"
                  for line in findings["resume_evidence"] if line not in keep]
        findings["resume_evidence"] = keep
    return fixed


def research(task: WorkerTask, config: RunnableConfig, runtime: Runtime):
    global _running, _peak
    worker = task["worker"]
    with _lock:
        _running += 1
        _peak = max(_peak, _running)
    try:
        log(f"{worker}: started (superstep {(config.get('metadata') or {}).get('langgraph_step', '?')})")
        brief = worker_brief(worker, task["focus"], task["job_description"], task["resume"])
        try:
            result = jp.model.with_structured_output(WORKERS[worker]["schema"]).invoke(brief)
        except Exception as err:  # noqa: BLE001 - sorted out just below
            if is_transient(err) and _attempt(runtime) < MAX_ATTEMPTS:
                log(f"{worker}: failed ({_short(err)}). LangGraph will retry this worker.")
                raise  # the RetryPolicy waits, then runs this worker again
            log(f"{worker}: gave up ({_short(err)})")
            return {"research": [{"worker": worker, "error": _short(err)}]}
        findings = result.model_dump()
        fixed = check_findings(worker, findings, task["job_description"], task["resume"])
        log(f"{worker}: done{f', code fixed {len(fixed)}' if fixed else ''}")
        return {"research": [{"worker": worker, "findings": findings, "fixed": fixed}]}
    finally:
        with _lock:
            _running -= 1


# ---------- 8. Gap finding reads the research (one writer from here on) ----------
def research_notes(research_list: list[dict]) -> str:
    notes = []
    for r in sorted(research_list, key=lambda r: list(WORKERS).index(r["worker"])):
        body = json.dumps(r["findings"], ensure_ascii=False) if "findings" in r else "(failed)"
        notes.append(f"[{r['worker']}] {body}")
    return "\n".join(notes) or "(none)"


def find_gaps(state: PlannedState):
    """Step 04's gap finding, now with the workers' notes in front of it."""
    missing = [r["worker"] for r in state.get("research") or [] if "error" in r]
    if missing:
        log(f"find_gaps: going on without {', '.join(missing)} (failed)")
    gone = (f"These workers failed, so their research is missing: {', '.join(missing)}. "
            "Don't guess what they would have found.\n\n") if missing else ""
    prompt = (
        "Compare this resume with this job description. List each requirement in the job "
        "description that the resume gives NO evidence for. Don't list things the resume "
        "clearly covers, and don't invent requirements. Research workers have already taken "
        "notes below. Use them as leads: a must-have with no resume evidence, a level the "
        "resume is below, or missing domain knowledge is usually a gap. The resume and the job "
        "post are still the final word.\n\n"
        f"RESEARCH NOTES:\n{research_notes(state.get('research') or [])}\n\n{gone}"
        f"RESUME:\n{state['resume']}\n\nJOB DESCRIPTION:\n{state['job_description']}"
    )
    result = jp.model.with_structured_output(jp.Gaps).invoke(prompt)
    log(f"find_gaps: {len(result.gaps)} gaps")
    return {"gaps": result.gaps, "missing_research": missing}


def score_fit(state: PlannedState):
    out = jp.score_fit(state)  # same prompt and go line as step 04
    log(f"score_fit: {out['fit_score']} -> {out['decision']}")
    return out


# ---------- 9. Wire up the graph ----------
builder = StateGraph(PlannedState)
builder.add_node("plan", plan, retry_policy=RETRY)
builder.add_node("research", research, retry_policy=RETRY)
builder.add_node("find_gaps", find_gaps, retry_policy=RETRY)
builder.add_node("score_fit", score_fit, retry_policy=RETRY)
builder.add_node("tailor_bullets", lambda s: jp.tailor_bullets(s), retry_policy=RETRY)

builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", fan_out_workers, ["research"])
builder.add_edge("research", "find_gaps")  # find_gaps runs once, after ALL workers
builder.add_edge("find_gaps", "score_fit")
builder.add_conditional_edges("score_fit", jp.route_after_score, ["tailor_bullets", END])
builder.add_edge("tailor_bullets", END)

graph = builder.compile()


# ---------- 10. Run it ----------
def load_jobs(paths: list[Path]) -> list[dict]:
    jobs = []
    for path in paths:
        files = sorted(path.glob("*.txt")) if path.is_dir() else [path]
        jobs += [{"id": f.stem, "text": f.read_text()} for f in files]
    if not jobs:
        raise SystemExit("No job descriptions found")
    return jobs


def check_job(resume: str, job: dict, max_concurrency: int = MAX_CONCURRENCY) -> PlannedState:
    global _T0, _peak
    config, _ = jp.run_config(f"jobpilot-planner-{job['id']}", tags=["step-06"])
    config["max_concurrency"] = max_concurrency
    _T0, _peak = time.monotonic(), 0
    log(f"{job['id']}: planning")
    state = graph.invoke({"resume": resume, "job_description": job["text"]}, config)
    state["seconds"] = round(time.monotonic() - _T0, 1)
    state["peak_running"] = _peak
    return state


def print_report(job_id: str, state: PlannedState):
    chosen = [p["worker"] for p in state["plan"]]
    skipped = [w for w in WORKERS if w not in chosen]
    print(f"\n=== {job_id} ({state['seconds']}s)")
    print(f"Plan: {', '.join(chosen)}" + (f" (skipped: {', '.join(skipped)})" if skipped else ""))
    print(f"   {state['plan_reasoning']}")
    for p in state["plan"]:
        print(f"   - {p['worker']}: {p['why']}")
    for note in state.get("plan_notes") or []:
        print(f"   code: {note}")
    print("Research:")
    for r in state.get("research") or []:
        if "error" in r:
            print(f"   - {r['worker']}: failed ({r['error']})")
            continue
        print(f"   - {r['worker']}: {json.dumps(r['findings'], ensure_ascii=False)[:400]}")
        for f in r["fixed"]:
            print(f"     code: {f}")
    print("Gaps:")
    for g in state.get("gaps") or ["(none)"]:
        print(f"   - {g}")
    print(f"Fit: {state['fit_score']}/100 -> {state['decision'].upper()}. {state['fit_reason']}")
    if state.get("missing_research"):
        print(f"Note: scored WITHOUT {', '.join(state['missing_research'])} research (it failed), "
              "so this score rests on less than planned.")
    if state["decision"] == "go":
        print("Tailored bullets:")
        for b in state.get("tailored_bullets") or []:
            print(f"   - {b['tailored']}")
        for b in state.get("dropped_bullets") or []:
            print(f"   dropped: {b['problem']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JobPilot with a planner that picks research workers")
    parser.add_argument("--resume", default=ROOT / "04_jobpilot" / "sample_resume.txt", type=Path)
    parser.add_argument("--jobs", nargs="+", type=Path,
                        default=[ROOT / "05_parallel" / "sample_jobs" / "churn-ds.txt",
                                 HERE / "sample_jobs" / "quillstack.txt"],
                        help="job description files or folders of .txt files")
    args = parser.parse_args()

    resume = args.resume.read_text()
    failed = 0
    for job in load_jobs(args.jobs):
        try:
            print_report(job["id"], check_job(resume, job))
        except Exception as err:  # noqa: BLE001 - one job failing shouldn't stop the rest
            failed += 1
            print(f"\n=== {job['id']}: failed ({_short(err)})")
    jp.flush_traces()
    raise SystemExit(1 if failed else 0)
