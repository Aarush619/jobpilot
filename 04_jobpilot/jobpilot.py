"""
Step 4: JobPilot's first real graph, the job fit check.

You give it a resume and a job description. It finds the gaps, scores the fit and
makes a go / no-go call. Only on a "go" does it rewrite resume bullets for the job.

The graph:   START -> find_gaps -> score_fit --(go?)--> tailor_bullets -> END
                                                 `--(no-go)--> END

Think of the state as one folder passed from desk to desk. Each desk (node) reads
the folder and writes its own section back:
  - find_gaps       writes `gaps`
  - score_fit       writes `fit_score`, `fit_reason` and `decision`
  - tailor_bullets  writes `tailored_bullets` (only visited on a "go")

New ideas in this step:
- A custom state (a TypedDict with named fields) instead of a list of messages
- Structured output: the LLM fills in a Pydantic form, so nodes get clean fields, not prose
- The LLM scores, but plain code makes the go / no-go call, so the rule is always the same
- A plain-code faithfulness check: a tailored bullet is kept only if it points to a real
  resume line and adds no number that line doesn't have
- A plain-code numbers check: a tailored bullet must also KEEP every number its line has
  (2,000 accounts, 6 hours to 30 minutes, 40 managers). Numbers are what make a bullet strong.

Run:   python 04_jobpilot/jobpilot.py
Yours: python 04_jobpilot/jobpilot.py --resume path/to/resume.txt --jd path/to/jd.txt
Needs: GROQ_API_KEY (free at console.groq.com/keys)
Tip:   keep your real resume out of git, e.g. in 04_jobpilot/private/ (ignored by .gitignore).
"""

import argparse
import importlib.util
import os
import re
from pathlib import Path
from typing import Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

HERE = Path(__file__).parent

# The score at or above which JobPilot says "go". Plain code, easy to change.
FIT_THRESHOLD = int(os.getenv("FIT_THRESHOLD", "70"))


# ---------- 1. The state: the folder that moves from desk to desk ----------
class JobState(TypedDict, total=False):
    resume: str
    job_description: str
    gaps: list[str]
    fit_score: int
    fit_reason: str
    decision: Literal["go", "no-go"]
    tailored_bullets: list[dict]
    dropped_bullets: list[dict]  # rewrites the code checks threw out, each with the reason


# ---------- 2. The model, plus the "forms" it fills in ----------
# Free models have daily limits, so JobPilot has an ordered list of candidate models
# (GPT-OSS 120B first) and moves to the next one by itself when one is out. The shared
# code is in llm_failover.py. MODELS (a list) > MODEL (exactly one, no failover) > default.
_spec = importlib.util.spec_from_file_location("llm_failover", HERE.parent / "llm_failover.py")
llm_failover = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_failover)


def make_model(name, rate_limiter=None):
    return init_chat_model(name, temperature=0, rate_limiter=rate_limiter,
                           **llm_failover.agent_kwargs(name))


model = llm_failover.FailoverModel(
    llm_failover.parse_list("MODELS", "MODEL", llm_failover.DEFAULT_AGENT_MODELS), make_model,
    name="agent",
    # Groq's free tier allows only a few requests a minute (shared by every candidate).
    rate_limiter=InMemoryRateLimiter(requests_per_second=float(os.getenv("AGENT_RPS", "0.4"))),
)


class Gaps(BaseModel):
    gaps: list[str] = Field(
        description="Requirements from the job description that the resume shows no "
        "evidence for. One short line each. Empty if there are none."
    )


class FitScore(BaseModel):
    reason: str = Field(description="Two or three sentences on why, written before the score.")
    score: int = Field(ge=0, le=100, description="How well the resume fits the job, 0 to 100.")


class TailoredBullet(BaseModel):
    requirement: str = Field(default="", description="The requirement from the job description "
                             "that this bullet shows, copied from the job description.")
    source: str = Field(description="The resume bullet this is based on, copied word for word.")
    tailored: str = Field(description="The rewritten bullet, using only facts from the source "
                          "and keeping every number in it.")


class Tailored(BaseModel):
    bullets: list[TailoredBullet]


# ---------- 3. The three nodes (desks) ----------
def find_gaps(state: JobState):
    """Desk 1: what does the job ask for that the resume doesn't show?"""
    prompt = (
        "Compare this resume with this job description. List each requirement in the job "
        "description that the resume gives NO evidence for. Don't list things the resume "
        "clearly covers, and don't invent requirements.\n\n"
        f"RESUME:\n{state['resume']}\n\nJOB DESCRIPTION:\n{state['job_description']}"
    )
    result = model.with_structured_output(Gaps).invoke(prompt)
    return {"gaps": result.gaps}


def score_fit(state: JobState):
    """Desk 2: score the fit. The LLM gives the score; code makes the call."""
    gaps = "\n".join(f"- {g}" for g in state["gaps"]) or "(none)"
    prompt = (
        "Score how well this resume fits this job, from 0 to 100. Weigh must-have "
        "requirements far more than nice-to-haves. A missing must-have should cost a lot; "
        "a missing nice-to-have only a little. Explain your reason first, then give the score.\n\n"
        f"RESUME:\n{state['resume']}\n\nJOB DESCRIPTION:\n{state['job_description']}\n\n"
        f"GAPS ALREADY FOUND:\n{gaps}"
    )
    result = model.with_structured_output(FitScore).invoke(prompt)
    decision = "go" if result.score >= FIT_THRESHOLD else "no-go"
    return {"fit_score": result.score, "fit_reason": result.reason, "decision": decision}


# These two rules also go into step 05's one-bullet prompt, so both steps ask for the same thing.
KEEP_NUMBERS_RULE = (
    "Keep EVERY number and the scale it shows, written the same way: counts, amounts, "
    "percentages, times, how many people or users, how often (\"a month\", \"every quarter\"). "
    "These are what make a bullet strong. Don't drop, round or replace them with vague words."
)
# Added after the Dec 22 eval (results 3c6a2a6): with only the numbers rule, rewrites kept their
# numbers but tacked on endings that claimed more ("showcasing ... a cloud-ready stack",
# "production-grade", "feature translation"), and truth fell from 5.0 to 4.1.
NO_NEW_CLAIMS_RULE = (
    "Fit the bullet to the job ONLY by choosing which of its own facts to lead with, and by "
    "using the job's words for things the bullet already says. Don't add an ending that says "
    "what the bullet shows or proves (\"demonstrating ...\", \"showcasing ...\", "
    "\"illustrating ...\", \"highlighting ...\"). Don't add words that raise its level, scope "
    "or setting (\"production-grade\", \"cloud-ready\", \"end-to-end\", \"designed\" for "
    "\"ran\", \"led\" for \"worked on\"). If the bullet doesn't say it, leave it out."
)


# Added after the Dec 22 combined eval (results a4c623a): with padding gone, the AI engineer
# job's list still had A/B-testing and presenting bullets that don't fit that role (quality
# 1 and 2). "Up to 5" read as "fill 5", so now a bullet has to name the requirement it shows.
ONLY_RELEVANT_RULE = (
    "Only pick a bullet that shows a requirement named in the job description, and copy that "
    "requirement into `requirement`. Leave out every bullet that shows none of them, even if "
    "that leaves fewer than 5, or none. Fewer strong bullets beat a full list."
)


def tailor_bullets(state: JobState):
    """Desk 3 (only on a go): rewrite the real bullets that fit the job, in the job's language."""
    prompt = (
        "Rewrite the bullets from this resume that speak to this job, at most 5. Rules:\n"
        f"- {ONLY_RELEVANT_RULE}\n"
        "- Start from a real bullet and copy it word for word into `source`.\n"
        "- Use ONLY facts that are in that bullet. Never add a tool, number, result or "
        "responsibility it doesn't state. Rewording and reordering is fine.\n"
        f"- {KEEP_NUMBERS_RULE}\n"
        f"- {NO_NEW_CLAIMS_RULE}\n\n"
        f"RESUME:\n{state['resume']}\n\nJOB DESCRIPTION:\n{state['job_description']}"
    )
    result = model.with_structured_output(Tailored).invoke(prompt)
    kept, dropped = [], []
    for b in result.bullets:
        problem = check_bullet(b.source, b.tailored, state["resume"])
        if problem:
            dropped.append({**b.model_dump(), "problem": problem})
        else:
            kept.append(b.model_dump())
    return {"tailored_bullets": kept, "dropped_bullets": dropped}


# ---------- 4. The code checks: faithful, and keeps its numbers (plain code, no LLM) ----------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip(" -•*\t\n"))


_NUMBER = r"\d+(?:[.,]\d+)*"


def _same_number(n: str) -> str:
    """Take out thousands commas, so "2,000" and "2000" count as the same number."""
    return re.sub(r",(?=\d{3})", "", n)


def _numbers(text: str) -> set[str]:
    return {_same_number(n) for n in re.findall(_NUMBER, text)}


def is_faithful(source: str, tailored: str, resume: str) -> bool:
    """Keep a bullet only if its source is really in the resume and it adds no new numbers.

    This can't catch every invented claim, but it catches the two most common ones:
    a bullet made up from nothing, and a metric that was never there.
    """
    if not source.strip() or _norm(source) not in _norm(resume):
        return False
    return _numbers(tailored) <= _numbers(source)


def dropped_numbers(source: str, tailored: str) -> list[str]:
    """Numbers the source line has that the rewrite lost (e.g. "2,000" accounts gone),
    written as the source writes them, in the order they appear."""
    have = _numbers(tailored)
    return list(dict.fromkeys(n for n in re.findall(_NUMBER, source) if _same_number(n) not in have))


def check_bullet(source: str, tailored: str, resume: str) -> str | None:
    """All the plain-code checks on one tailored bullet. None means keep it; otherwise the
    reason it was thrown out. The faithfulness check runs first, since a made-up number
    is worse than a lost one."""
    if not source.strip() or _norm(source) not in _norm(resume):
        return "its source is not a line in the resume"
    added = sorted(_numbers(tailored) - _numbers(source))
    if added:
        return f"adds number(s) the source doesn't have: {', '.join(added)}"
    lost = dropped_numbers(source, tailored)
    if lost:
        return f"drops number(s) from the source: {', '.join(lost)}"
    return None


# ---------- 5. The conditional edge: only a "go" gets tailored bullets ----------
def route_after_score(state: JobState) -> Literal["tailor_bullets", "__end__"]:
    return "tailor_bullets" if state["decision"] == "go" else END


# ---------- 6. Wire up the graph ----------
builder = StateGraph(JobState)
builder.add_node("find_gaps", find_gaps)
builder.add_node("score_fit", score_fit)
builder.add_node("tailor_bullets", tailor_bullets)

builder.add_edge(START, "find_gaps")
builder.add_edge("find_gaps", "score_fit")
builder.add_conditional_edges("score_fit", route_after_score)
builder.add_edge("tailor_bullets", END)

graph = builder.compile()  # no checkpointer: one fit check is one short run


# ---------- Optional tracing with Langfuse ----------
# Switches on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set
# (plus LANGFUSE_BASE_URL if you're not on the EU cloud). Nothing else changes.
def run_config(thread_id: str, tags=None):
    """Build the graph config for one run, with tracing if it's enabled.

    Returns (config, handler). handler is None when tracing is off.
    """
    config = {"configurable": {"thread_id": thread_id}}
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return config, None
    from langfuse.langchain import CallbackHandler

    handler = CallbackHandler()
    config["callbacks"] = [handler]  # every node and LLM call becomes a step in the trace
    config["metadata"] = {
        "langfuse_session_id": thread_id,
        "langfuse_tags": tags or [],
    }
    return config, handler


def flush_traces():
    """Send any buffered traces before a short script exits."""
    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        from langfuse import get_client

        get_client().shutdown()


# ---------- 7. Run it ----------
def check_fit(resume: str, job_description: str, thread_id: str = "jobpilot-fit") -> JobState:
    config, _ = run_config(thread_id, tags=["step-04"])
    state = {"resume": resume, "job_description": job_description}
    for update in graph.stream(state, config, stream_mode="updates"):
        for node_name in update:
            print(f"--- [{node_name}] done")
        state.update(*update.values())
    return state


def print_report(state: JobState):
    print("\n=== GAPS")
    for g in state.get("gaps") or ["(none found)"]:
        print(f"- {g}")
    print(f"\n=== FIT: {state['fit_score']}/100 -> {state['decision'].upper()} (go at {FIT_THRESHOLD}+)")
    print(state["fit_reason"])
    if state["decision"] == "go":
        print("\n=== TAILORED BULLETS")
        for b in state.get("tailored_bullets") or []:
            shows = f"\n    (shows: {b['requirement']})" if b.get("requirement") else ""
            print(f"- {b['tailored']}\n    (from: {b['source']}){shows}")
        if not state.get("tailored_bullets"):
            print("(none passed the code checks)")
        for b in state.get("dropped_bullets") or []:
            print(f"- DROPPED ({b['problem']}): {b['tailored']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JobPilot fit check")
    parser.add_argument("--resume", default=HERE / "sample_resume.txt", type=Path)
    parser.add_argument("--jd", default=HERE / "sample_jd.txt", type=Path)
    args = parser.parse_args()

    result = check_fit(args.resume.read_text(), args.jd.read_text())
    print_report(result)
    flush_traces()
