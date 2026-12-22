"""
Offline test for step 06. Runs the real planner graph with a FAKE model, so it costs no
API calls and needs no key. Each fake call sleeps a little, like a real one.

It checks that:
  - the company worker runs for every job, and the planner's choice decides the rest: a
    familiar role adds only must-haves, a lead role at a startup adds seniority too
  - code keeps the plan in bounds: unknown workers and repeats are dropped, the picks are
    capped at MAX_WORKERS, a pick of company isn't run twice, and an empty pick falls back
    to must_haves
  - every worker gets all five parts of its brief, plus the planner's focus for this job
  - the chosen workers run side by side, and max_concurrency caps them
  - the code checks clear a resume line or job-post phrase that isn't really there
  - gap finding runs once, after all the workers, and reads every worker's notes
  - fail soft: a worker that fails once with a short-lived error is retried and works; one
    that keeps failing, or fails with a bug, is recorded, the job is still scored with the
    other workers' notes, and the result says which research is missing
  - a go still gets step 04's tailored bullets, and a no-go doesn't

Run:   python 06_planner/test_planner.py
"""

import importlib.util
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "fake-key-for-offline-test")  # never used: the model is faked
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "MODELS", "MODEL", "MAX_WORKERS"):
    os.environ.pop(key, None)

HERE = Path(__file__).parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("planner_jobpilot", HERE / "planner_jobpilot.py")
pl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pl)
jp = pl.jp

RESUME = (ROOT / "04_jobpilot" / "sample_resume.txt").read_text()
REAL_LINE = "Built a RAG chatbot over 3,000 internal support documents using LangChain and a vector database"
CALL_SECONDS = 0.3

# What the fake planner picks for each company (worker names, in order).
PLANS = {
    "Lumen Telecom": ["must_haves"],                                   # a role like the resume's
    "Quillstack": ["seniority", "must_haves"],                         # a lead role at a startup
    "Northwind Health": ["must_haves", "domain", "web_search", "domain"],  # unknown + repeat
    "Overflow Co": ["must_haves", "seniority", "domain"],              # one more than the cap
    "Empty Co": [],                                                    # nothing valid
    "Company Co": ["company", "must_haves"],                           # picks the always-on worker
    "Flaky Co": ["must_haves"],
    "Down Co": ["must_haves"],                                         # company keeps failing
    "Broken Co": ["must_haves", "seniority"],
}
SCORES = {"Lumen Telecom": 85, "Quillstack": 55}


class FakeModel:
    """Stands in for step 04's FailoverModel."""

    def __init__(self):
        self.models, self.dead = ["fake"], {}
        self.calls, self.prompts = [], []
        self.flaky_failures = 0
        self._lock = threading.Lock()

    def with_structured_output(self, schema):
        return _FakeView(self, schema)

    def count(self, schema, company=None):
        return sum(1 for s, c in self.calls if s == schema and (company is None or c == company))


class _FakeView:
    def __init__(self, parent, schema):
        self.parent, self.schema = parent, schema

    def invoke(self, prompt):
        p, name = self.parent, self.schema.__name__
        company = next((c for c in PLANS if c in prompt), None)
        with p._lock:
            p.calls.append((name, company))
            p.prompts.append((name, company, prompt))
            if company == "Flaky Co" and name == "CompanySignals" and p.flaky_failures == 0:
                p.flaky_failures += 1
                raise jp.llm_failover.AllModelsUnavailable("fake: every model busy for this call")
            if company == "Down Co" and name == "CompanySignals":
                raise jp.llm_failover.AllModelsUnavailable("fake: still busy, every try")
        if company == "Broken Co" and name == "Seniority":
            raise ValueError("fake: a bug, not worth retrying")
        time.sleep(CALL_SECONDS)
        if name == "Plan":
            return self.schema(reasoning=f"fake plan for {company}", picks=[
                {"worker": w, "why": f"fake why {w}", "focus": f"FOCUS-{w}-{company}"}
                for w in PLANS[company]])
        if name == "MustHaves":
            return self.schema(requirements=[
                {"text": "RAG", "kind": "must-have", "evidence": REAL_LINE},
                {"text": "lead role", "kind": "must-have",
                 "evidence": "Led a team of 10 engineers"},  # not in the resume: code clears it
            ])
        if name == "Seniority":
            return self.schema(level_asked="lead", years_asked=6,
                               signals=["mentor the engineers", "manage a team of 20"],  # 2nd is made up
                               resume_years=5, verdict="below")
        if name == "CompanySignals":
            return self.schema(post_says=["early-stage team"], stage="startup",
                               open_questions=["funding and runway"])
        if name == "DomainFit":
            return self.schema(domain="healthcare", domain_asks=["clinical records"],
                               resume_evidence=["Worked on hospital billing data"],  # made up
                               covered="no")
        if name == "Gaps":
            return self.schema(gaps=[f"fake gap for {company}"])
        if name == "FitScore":
            return self.schema(reason=f"fake reason for {company}", score=SCORES.get(company, 40))
        if name == "Tailored":
            return self.schema(bullets=[{"source": REAL_LINE, "tailored": REAL_LINE + " for support teams"}])
        raise AssertionError(f"unexpected form {name}")


def fake_job(company):
    return {"id": company.lower().replace(" ", "-"),
            "text": f"Engineer, {company}\nYou will mentor the engineers on the team.\n- Python and SQL"}


JOBS = {j["id"]: j for j in pl.load_jobs([ROOT / "05_parallel" / "sample_jobs" / "churn-ds.txt",
                                          HERE / "sample_jobs"])}
failures = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


def run(job, max_concurrency=3):
    jp.model = FakeModel()
    state = pl.check_job(RESUME, job, max_concurrency=max_concurrency)
    pl.print_report(job["id"], state)
    return state, jp.model


# 1. A familiar role: one worker, then a go with tailored bullets.
state, m = run(JOBS["churn-ds"])
check([p["worker"] for p in state["plan"]] == ["company", "must_haves"],
      "familiar role: company (always) plus the planner's one pick")
check(m.count("MustHaves") == 1 and m.count("CompanySignals") == 1
      and m.count("Seniority") == 0 and m.count("DomainFit") == 0,
      "familiar role: the skipped workers cost no calls")
plan_prompt = next(p for n, c, p in m.prompts if n == "Plan")
check("- company:" not in plan_prompt and "- seniority:" in plan_prompt,
      "the planner's menu leaves out the company worker, which always runs")
check(state["decision"] == "go" and m.count("Tailored") == 1 and state.get("tailored_bullets"),
      "a go still gets step 04's tailored bullets")

# 2. An unknown startup: three workers, side by side.
state, m = run(JOBS["quillstack"])
check([p["worker"] for p in state["plan"]] == ["company", "seniority", "must_haves"],
      "lead role at a startup: company, then seniority and must_haves")
check(sorted(r["worker"] for r in state["research"]) == ["company", "must_haves", "seniority"],
      "every worker's notes reached state (the reducer joined them)")
check(state["peak_running"] == 3, f"the three workers ran side by side (peak {state['peak_running']})")
briefs = [(n, prompt) for n, c, prompt in m.prompts if n in ("MustHaves", "Seniority", "CompanySignals")]
heads = ["OBJECTIVE", "OUTPUT FORMAT", "TOOLS AND SOURCES", "BOUNDARIES", "SHARED DECISIONS"]
check(len(briefs) == 3 and all(all(h in p for h in heads) for _, p in briefs),
      "every worker brief has all five parts")
focus_of = {"MustHaves": "FOCUS-must_haves-Quillstack", "Seniority": "FOCUS-seniority-Quillstack",
            "CompanySignals": "what the post says about the company"}
check(all(focus_of[n] in p and sum(f in p for f in focus_of.values()) == 1 for n, p in briefs),
      "every brief carries its own focus (the planner's, or company's fixed one) and no other")
check(all("no web access" in p for _, p in briefs), "every brief says the worker has no tools or web")
by_worker = {r["worker"]: r for r in state["research"]}
check(by_worker["must_haves"]["findings"]["requirements"][1]["evidence"] == ""
      and by_worker["must_haves"]["findings"]["requirements"][0]["evidence"] == REAL_LINE,
      "code cleared made-up resume evidence and kept the real line")
check(by_worker["seniority"]["findings"]["signals"] == ["mentor the engineers"],
      "code dropped a seniority phrase that isn't in the job post")
gap_prompts = [p for n, c, p in m.prompts if n == "Gaps"]
check(m.count("Gaps") == 1, "find_gaps ran once, after all the workers (one writer)")
check(gap_prompts and all(f"[{w}]" in gap_prompts[0] for w in ("must_haves", "seniority", "company")),
      "find_gaps read every worker's notes")
check(m.calls.index(("Gaps", "Quillstack")) > max(i for i, c in enumerate(m.calls)
                                                  if c[0] in ("MustHaves", "Seniority", "CompanySignals")),
      "find_gaps started only after the last worker")
check(state["decision"] == "no-go" and m.count("Tailored") == 0, "a no-go gets no tailored bullets")
parallel_seconds = state["seconds"]

# 3. Same startup, one worker at a time.
state, m = run(JOBS["quillstack"], max_concurrency=1)
check(state["peak_running"] == 1, "max_concurrency 1 runs one worker at a time")
check(state["seconds"] > parallel_seconds + 0.4,
      f"one at a time is slower ({state['seconds']}s vs {parallel_seconds}s)")

# 4. Code keeps the plan in bounds.
state, m = run(fake_job("Northwind Health"))
check([p["worker"] for p in state["plan"]] == ["company", "must_haves", "domain"],
      "an unknown worker and a repeat were dropped")
check(len(state["plan_notes"]) == 2, "both drops were noted")
check(any(r["worker"] == "domain" and r["findings"]["resume_evidence"] == [] for r in state["research"]),
      "code dropped made-up domain evidence")
state, m = run(fake_job("Overflow Co"))
check(len(state["plan"]) == 1 + pl.MAX_WORKERS and m.count("DomainFit") == 0,
      f"the picks were capped at {pl.MAX_WORKERS}, and the one over the cap never ran")
state, m = run(fake_job("Empty Co"))
check([p["worker"] for p in state["plan"]] == ["company", "must_haves"] and m.count("MustHaves") == 1,
      "an empty pick fell back to must_haves")
state, m = run(fake_job("Company Co"))
check([p["worker"] for p in state["plan"]] == ["company", "must_haves"] and m.count("CompanySignals") == 1,
      "a pick of company didn't run it twice")
check(pl.check_plan([{"worker": "Company ", "why": "", "focus": ""}])[0][0]["worker"] == "company",
      "worker names are matched without case or spaces")

# 5. Failures.
state, m = run(fake_job("Flaky Co"))
check(m.count("CompanySignals") == 2
      and "findings" in next(r for r in state["research"] if r["worker"] == "company"),
      "a worker with a short-lived error was retried and then worked")
check(state.get("missing_research") == [], "nothing flagged missing when the retry worked")

import contextlib, io  # noqa: E402
state, m = run(fake_job("Down Co"))
check(m.count("CompanySignals") == pl.MAX_ATTEMPTS,
      f"a worker that keeps failing was tried {pl.MAX_ATTEMPTS} times, then given up")
check(state.get("missing_research") == ["company"] and "fit_score" in state,
      "the job carried on and was scored, with company flagged as missing")
gap_prompt = next(p for n, c, p in m.prompts if n == "Gaps")
check("[must_haves]" in gap_prompt and "research is missing: company" in gap_prompt,
      "gap finding used the other notes and was told company research is missing")
out = io.StringIO()
with contextlib.redirect_stdout(out):
    pl.print_report("down-co", state)
check("scored WITHOUT company research" in out.getvalue(), "the report flags the missing research")
state, m = run(fake_job("Broken Co"))
errors = [r for r in state["research"] if "error" in r]
check(len(errors) == 1 and errors[0]["worker"] == "seniority" and m.count("Seniority") == 1,
      "a broken worker was recorded, not retried")
check("fit_score" in state and m.count("Gaps") == 1, "the job was still scored without it")
check(state.get("missing_research") == ["seniority"], "and the result flags seniority as missing")

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED")
raise SystemExit(1 if failures else 0)
