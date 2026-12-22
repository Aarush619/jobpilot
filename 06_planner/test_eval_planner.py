"""
Offline test for the planner eval. Runs eval_planner.py with a FAKE planner, so it costs
no API calls and needs no key.

It checks that:
  - a plan with every expected worker and nothing wasted passes
  - a plan missing an expected worker fails, with that worker listed as missed
  - a pick that would only waste a call fails, with that pick listed as wasted
  - the company worker (always on) isn't graded
  - a pick that check_plan drops (an unknown worker) is noted, not graded
  - a planner call that fails is recorded, and the other jobs are still graded
  - the report and both result files are written

Run:   python 06_planner/test_eval_planner.py
"""

import importlib.util
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "fake-key-for-offline-test")
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "MODELS", "MODEL", "MAX_WORKERS"):
    os.environ.pop(key, None)

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("eval_planner", HERE / "eval_planner.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
pl, jp = ev.pl, ev.jp

# What the fake planner picks, keyed by a phrase in each job post.
FAKE_PICKS = {
    "Lumen Telecom": ["must_haves"],                    # right
    "Quillstack": ["must_haves"],                       # misses seniority
    "Northwind Health": ["company", "must_haves"],      # company is always on: not graded
    "Carewell Clinics": ["domain", "seniority"],        # wastes seniority, misses must_haves
    "Tallyhand": ["seniority", "web_search"],           # right, plus an unknown worker
}


class FakeModel:
    def __init__(self):
        self.models, self.dead, self.used = ["fake"], {}, ["fake"]
        self.fail = None

    def with_structured_output(self, schema):
        assert schema.__name__ == "Plan", schema
        return self

    def invoke(self, prompt):
        company = next(c for c in FAKE_PICKS if c in prompt)
        if company == self.fail:
            raise ValueError("fake: planner broke")
        return pl.Plan(reasoning=f"fake reasoning for {company}",
                       picks=[{"worker": w, "why": "fake", "focus": "fake"} for w in FAKE_PICKS[company]])


failures = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


# The score function on its own.
check(ev.score(["must_haves"], ["must_haves"], ["seniority"])["pass"], "full coverage, nothing wasted: pass")
s = ev.score(["must_haves"], ["seniority", "must_haves"], [])
check(not s["pass"] and s["coverage"] == 0.5 and s["missed"] == ["seniority"], "half coverage: fail, missed listed")
s = ev.score(["seniority", "domain"], ["domain"], ["seniority"])
check(not s["pass"] and s["wasted"] == ["seniority"], "a wasted pick fails even with full coverage")

# The whole eval, with the fake planner.
jp.model = FakeModel()
with tempfile.TemporaryDirectory() as tmp:
    out = ev.main(out_dir=Path(tmp))
    files_ok = (Path(tmp) / "last_eval.txt").exists() and \
        json.loads((Path(tmp) / "eval_results.json").read_text())["summary"]["jobs"] == 5
rows = {r["id"]: r for r in out["rows"]}
check(rows["churn-ds"]["pass"], "churn-ds: the right pick passes")
check(not rows["quillstack"]["pass"] and rows["quillstack"]["missed"] == ["seniority"],
      "quillstack: missing seniority fails")
check(rows["ai-engineer"]["picked"] == ["must_haves"] and rows["ai-engineer"]["pass"],
      "ai-engineer: the always-on company worker isn't graded")
check(rows["carewell"]["wasted"] == ["seniority"] and rows["carewell"]["missed"] == ["must_haves"],
      "carewell: wasted and missed workers both listed")
check(rows["tallyhand"]["pass"] and any("web_search" in n for n in rows["tallyhand"]["plan_notes"]),
      "tallyhand: an unknown worker is noted by code, not graded")
s = out["summary"]
check((s["passed"], s["wasted_picks"], s["code_fixed_plans"], s["errors"]) == (3, 1, 2, 0),
      f"summary counts are right ({s})")
check(files_ok, "the report and both result files were written")

jp.model = FakeModel()
jp.model.fail = "Quillstack"
with tempfile.TemporaryDirectory() as tmp:
    out = ev.main(out_dir=Path(tmp))
rows = {r["id"]: r for r in out["rows"]}
check("error" in rows["quillstack"] and out["summary"]["errors"] == 1 and len(out["rows"]) == 5,
      "a failed planner call is recorded and the other jobs are still graded")

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED")
raise SystemExit(1 if failures else 0)
