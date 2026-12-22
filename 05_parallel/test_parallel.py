"""
Offline test for step 05. Runs the real parallel graph with a FAKE model, so it costs
no API calls and needs no key. Each fake call sleeps a little, like a real one.

It checks that:
  - every job's result reaches state (the reducer joins the branches' lists)
  - rank runs once, after all the branches, and orders jobs by score
  - max_concurrency caps how many branches run at once
  - a branch that fails once with a short-lived error is retried, and only that branch
  - a branch that fails for good is recorded as an error, and the others still finish
  - the bullet fan-out runs one branch per bullet for the best go, the code checks drop a
    bullet that adds a number and a bullet that loses one, and pick_best keeps the most
    relevant few
  - the keep-the-numbers and no-new-claims rules are in the prompt each bullet branch sends

Run:   python 05_parallel/test_parallel.py
"""

import importlib.util
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "fake-key-for-offline-test")  # never used: the model is faked
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "MODELS", "MODEL"):
    os.environ.pop(key, None)

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("parallel_jobpilot", HERE / "parallel_jobpilot.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)
jp = pj.jp

FAKE_SCORES = {"Lumen Telecom": 88, "Pocketly": 8, "Vectorly": 20, "Northwind Health": 66,
               "Flaky Co": 75, "Broken Co": 50}
CALL_SECONDS = 0.3


class FakeModel:
    """Stands in for step 04's FailoverModel."""

    def __init__(self):
        self.models, self.dead, self.used = ["fake"], {}, []
        self.calls = []
        self.flaky_failures = 0
        self.bullet_prompts = []
        self._lock = threading.Lock()

    def with_structured_output(self, schema):
        return _FakeView(self, schema)


class _FakeView:
    def __init__(self, parent, schema):
        self.parent, self.schema = parent, schema

    def invoke(self, prompt):
        p = self.parent
        company = next((c for c in FAKE_SCORES if c in prompt), None)
        with p._lock:
            p.calls.append((self.schema.__name__, company))
            if company == "Flaky Co" and p.flaky_failures == 0:
                p.flaky_failures += 1
                raise jp.llm_failover.AllModelsUnavailable("fake: every model busy for this call")
        if company == "Broken Co":
            raise ValueError("fake: a bug, not worth retrying")
        time.sleep(CALL_SECONDS)
        name = self.schema.__name__
        if name == "Gaps":
            return self.schema(gaps=["fake gap"])
        if name == "FitScore":
            return self.schema(reason=f"fake reason for {company}", score=FAKE_SCORES[company])
        if name == "OneBullet":
            bullet = prompt.split("BULLET:\n", 1)[1].split("\n\nJOB DESCRIPTION", 1)[0]
            relevance = 3 if "A/B" in bullet else 8 if "Python" in bullet else 6
            p.bullet_prompts.append(prompt)
            if "churn" in bullet.lower():  # adds a number the bullet doesn't have
                return self.schema(tailored=bullet + " for 99% of customers", relevance=9)
            if "Tableau" in bullet:  # loses a number: "used by 40 store managers" is gone
                return self.schema(tailored="Built SQL dashboards in Tableau", relevance=9)
            return self.schema(tailored="Reworded: " + bullet, relevance=relevance)
        raise AssertionError(f"unexpected form {name}")


def jobs(*extra):
    found = pj.load_jobs(HERE / "sample_jobs")
    for name in extra:
        found.append({"id": name.lower().replace(" ", "-"),
                      "text": f"Engineer, {name}\n- Python and SQL\n- churn models"})
    return found


RESUME = (HERE.parent / "04_jobpilot" / "sample_resume.txt").read_text()
failures = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


# 1. Four sample jobs, at most 3 at once.
jp.model = FakeModel()
state = pj.check_jobs(RESUME, jobs(), max_concurrency=3)
pj.print_report(state)
check(len(state["results"]) == 4, "all 4 results reached state (reducer joined them)")
check(state["ranking"] == ["churn-ds", "ai-engineer", "ml-infra", "ios-engineer"], "ranked by score")
check(state["best_job"] == "churn-ds", "best go is the churn job")
check(state["peak_running"] == 3, f"max_concurrency 3 respected (peak {state['peak_running']})")
bullets = state.get("tailored_bullets") or []
best = state.get("best_bullets") or []
n_bullets = len(pj.resume_bullets(RESUME))
check(len(bullets) == n_bullets, f"one bullet branch per resume bullet ({len(bullets)} of {n_bullets})")
check(any(not b["kept"] and "churn" in b["source"].lower() and "adds" in b["problem"] for b in bullets),
      "the bullet that added a number was dropped by the faithfulness check")
check(any(not b["kept"] and "Tableau" in b["source"] and b["problem"].endswith(": 40") for b in bullets),
      "the bullet that lost a number (40 managers) was dropped by the numbers check")
check(jp.model.bullet_prompts and all(jp.KEEP_NUMBERS_RULE in p and jp.NO_NEW_CLAIMS_RULE in p
                                      for p in jp.model.bullet_prompts),
      "every bullet prompt carries the keep-the-numbers and no-new-claims rules")
check(0 < len(best) <= pj.MAX_BULLETS, f"pick_best kept at most {pj.MAX_BULLETS} ({len(best)})")
check(all(b["kept"] and b["relevance"] >= pj.MIN_RELEVANCE for b in best),
      "only faithful, relevant bullets were kept")
check(not any("churn" in b["source"].lower() or "Tableau" in b["source"] or "A/B" in b["source"]
              for b in best),
      "the unfaithful, the number-losing and the low-relevance bullets were left out")
check([b["relevance"] for b in best] == sorted((b["relevance"] for b in best), reverse=True),
      "kept bullets are most relevant first")
parallel_seconds = state["seconds"]

# 2. Same jobs, one at a time: should take clearly longer.
jp.model = FakeModel()
state = pj.check_jobs(RESUME, jobs(), max_concurrency=1)
check(state["peak_running"] == 1, "max_concurrency 1 runs one branch at a time")
check(state["seconds"] > parallel_seconds * 1.5,
      f"one at a time is slower ({state['seconds']}s vs {parallel_seconds}s)")

# 3. One flaky job (fails once, then works) and one broken job (fails for good).
jp.model = FakeModel()
state = pj.check_jobs(RESUME, jobs("Flaky Co", "Broken Co"), max_concurrency=3)
pj.print_report(state)
by_id = {r["id"]: r for r in state["results"]}
check(by_id["flaky-co"].get("fit_score") == 75, "flaky job succeeded after a retry")
gap_calls = [c for c in jp.model.calls if c == ("Gaps", "Flaky Co")]
check(len(gap_calls) == 2, f"flaky job's first call ran twice (try 1 failed), got {len(gap_calls)}")
check(sum(1 for c in jp.model.calls if c == ("Gaps", "Lumen Telecom")) == 1,
      "the other branches were not re-run by the retry")
check("error" in by_id["broken-co"], "broken job recorded as an error, not retried")
check(sum(1 for c in jp.model.calls if c[1] == "Broken Co") == 1, "broken job tried only once")
check(len(state["ranking"]) == 5, "the other 5 jobs were still ranked")

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED")
raise SystemExit(1 if failures else 0)
