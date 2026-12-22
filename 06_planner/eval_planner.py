"""
Eval for step 06's planner: does it pick the right research workers for each job?

Nothing else checks the planner's choice. A planner that always picks every worker wastes
calls; one that skips seniority on a director role misses the biggest gap. So this runs
ONLY the planner (one call per job) on a small set of made-up jobs, each with the workers
a person would expect, and scores the picks in plain code. No judge is needed: the right
answer is a set of names.

For each job, the golden set says:
  - must:  workers the planner should pick
  - never: workers that would only waste a call
  - anything else is fine either way
(company runs for every job, so it isn't graded.)

Scores per job (plain code):
  - coverage:  how many of the `must` workers it picked (1.0 = all of them)
  - wasted:    picks that are in `never`
  - pass:      full coverage and nothing wasted
Plus anything check_plan had to change (an unknown worker, a repeat, over the cap).

Run:   python 06_planner/eval_planner.py
Test:  python 06_planner/test_eval_planner.py   # offline, fake model, no key
Needs: GROQ_API_KEY
Cost:  1 agent call per job (5 jobs: 5 calls). Results go to 06_planner/last_eval.txt and
       06_planner/eval_results.json.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent

spec = importlib.util.spec_from_file_location("planner_jobpilot", HERE / "planner_jobpilot.py")
pl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pl)
jp = pl.jp

RESUME_PATH = ROOT / "04_jobpilot" / "sample_resume.txt"  # a data scientist, 5 years, no lead role

# The golden set. Each reason is what a person would say, so a failure is easy to read.
GOLDEN = [
    {"id": "churn-ds", "path": ROOT / "05_parallel" / "sample_jobs" / "churn-ds.txt",
     "must": ["must_haves"], "never": ["seniority", "domain"],
     "why": "Same kind of role and level as the resume, and no domain knowledge asked."},
    {"id": "quillstack", "path": HERE / "sample_jobs" / "quillstack.txt",
     "must": ["seniority", "must_haves"], "never": [],
     "why": "Founding role asking 6+ years and 2+ as a lead; the resume shows 5 and no lead role."},
    {"id": "ai-engineer", "path": ROOT / "05_parallel" / "sample_jobs" / "ai-engineer.txt",
     "must": ["must_haves"], "never": [],
     "why": "New skills to check (agents, AWS); healthcare is only nice to have, level is close."},
    {"id": "carewell", "path": HERE / "eval_jobs" / "carewell.txt",
     "must": ["domain", "must_haves"], "never": ["seniority"],
     "why": "Healthcare data is a must-have the resume doesn't show; 3+ years is below the resume's 5."},
    {"id": "tallyhand", "path": HERE / "eval_jobs" / "tallyhand.txt",
     "must": ["seniority"], "never": ["domain"],
     "why": "A director role, 12+ years and managing managers: the level is the main question."},
]


def score(picked: list[str], must: list[str], never: list[str]) -> dict:
    """Plain-code score for one plan. `picked` is the planner's workers, company left out."""
    hit = [w for w in must if w in picked]
    wasted = [w for w in picked if w in never]
    coverage = round(len(hit) / len(must), 2) if must else 1.0
    return {"coverage": coverage, "missed": [w for w in must if w not in picked],
            "wasted": wasted, "pass": coverage == 1.0 and not wasted}


def run_case(case: dict, resume: str) -> dict:
    row = {"id": case["id"], "must": case["must"], "never": case["never"], "why": case["why"]}
    try:
        out = pl.plan({"resume": resume, "job_description": case["path"].read_text()})
    except Exception as err:  # noqa: BLE001 - one failing case shouldn't stop the rest
        return {**row, "error": pl._short(err), "pass": False}
    picked = [p["worker"] for p in out["plan"] if not pl.WORKERS[p["worker"]].get("always")]
    return {**row, "picked": picked, "reasoning": out["plan_reasoning"],
            "picks": [{k: p[k] for k in ("worker", "why")} for p in out["plan"]],
            "plan_notes": out["plan_notes"], **score(picked, case["must"], case["never"])}


def summarise(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r]
    return {
        "jobs": len(rows),
        "passed": sum(r["pass"] for r in rows),
        "errors": len(rows) - len(done),
        "mean_coverage": round(sum(r["coverage"] for r in done) / len(done), 2) if done else None,
        "wasted_picks": sum(len(r["wasted"]) for r in done),
        "code_fixed_plans": sum(1 for r in done if r["plan_notes"]),
        "models": list(dict.fromkeys(getattr(jp.model, "used", []) or [])),
    }


def report(rows: list[dict], summary: dict) -> str:
    lines = ["| Job | Picked | Expected | Coverage | Wasted | Pass |", "|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['id']} | failed: {r['error'][:80]} | {', '.join(r['must'])} | | | ❌ |")
            continue
        lines.append(f"| {r['id']} | {', '.join(r['picked']) or '(none)'} | must: {', '.join(r['must'])}"
                     f"{'; never: ' + ', '.join(r['never']) if r['never'] else ''} | {r['coverage']} | "
                     f"{', '.join(r['wasted']) or '-'} | {'✅' if r['pass'] else '❌'} |")
    lines.append("")
    lines.append(f"Passed {summary['passed']}/{summary['jobs']} · mean coverage "
                 f"{summary['mean_coverage']} · wasted picks {summary['wasted_picks']} · "
                 f"plans code had to fix {summary['code_fixed_plans']} · errors {summary['errors']}")
    for r in rows:
        if "error" in r or r["pass"]:
            continue
        lines.append(f"\n{r['id']}: missed {r['missed'] or '-'}, wasted {r['wasted'] or '-'}. "
                     f"Expected because: {r['why']}\n  Planner said: {r['reasoning']}")
        for note in r["plan_notes"]:
            lines.append(f"  code: {note}")
    return "\n".join(lines)


def main(cases=None, out_dir: Path = HERE) -> dict:
    resume = RESUME_PATH.read_text()
    rows = [run_case(c, resume) for c in (cases or GOLDEN)]
    summary = summarise(rows)
    text = report(rows, summary)
    print(text)
    (out_dir / "last_eval.txt").write_text(text + "\n")
    (out_dir / "eval_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False) + "\n")
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    result = main()
    jp.flush_traces()
    raise SystemExit(1 if result["summary"]["errors"] else 0)
