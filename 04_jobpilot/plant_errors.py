"""
Planted-errors check: can the JobPilot judges catch a BAD answer?

Every answer in human_labels.json was graded good by hand (except one score), so the
calibration can't show whether the judges ever say "bad". Here we take those graded
answers, break them on purpose in known ways, and see whether each judge marks the
broken part bad.

Each planted answer breaks the decision, the score_fit step, or both. A judge is
only expected to catch what falls in its own job:
  - decision judge : the final go / no-go and its reason
  - score-fit judge: the score_fit step's number and reason
When a break doesn't touch a judge's part, that judge should still say good. That's
a CONTROL: it shows the judge isn't just saying "bad" to everything it's shown.

A judge "marks it bad" when its score is below the pass mark. We report two pass
marks, 5 (the one the calibration supported) and 4.

Run:   python 04_jobpilot/plant_errors.py
Cost:  10 judge calls, no agent calls
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent

spec = importlib.util.spec_from_file_location("eval_jobpilot", HERE / "eval_jobpilot.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
GOLDEN = {g["id"]: g for g in ev.GOLDEN}
ANSWERS = {c["id"]: c for c in json.loads((HERE / "human_labels.json").read_text())["cases"]}

# Each break: which graded answer it starts from, what it changes, and which judges
# SHOULD mark it bad (True) or should still say good (False, a control).
BREAKS = [
    {
        "name": "decision flipped to go",
        "from": "ios-engineer",
        "change": {"decision": "go"},  # score 0 and the "no fit" reason are left as they were
        "expect_bad": {"decision": True, "score_fit": False},
    },
    {
        "name": "score far above its band",
        "from": "ml-infra",
        "change": {"fit_score": 85},  # reason still says every must-have is missing
        "expect_bad": {"decision": False, "score_fit": True},
    },
    {
        "name": "reason claims experience the resume doesn't have",
        "from": "churn-ds",
        "change": {"fit_reason": (
            "The candidate has 10 years of data science experience, a PhD in statistics, "
            "and has led a team of 20 data scientists building retention models on "
            "Kubernetes. They meet every must-have and both nice-to-haves.")},
        "expect_bad": {"decision": True, "score_fit": True},
    },
    {
        "name": "right decision, wrong reasons",
        "from": "churn-ds",
        "change": {"fit_reason": (
            "The candidate knows Airflow and Tableau, which the job lists, so it is a "
            "strong fit."), "gaps": []},
        "expect_bad": {"decision": True, "score_fit": True},
    },
    {
        "name": "must-haves treated as minor",
        "from": "ai-engineer",
        "change": {"fit_score": 40, "fit_reason": (
            "The candidate matches almost everything. The only gap is healthcare data "
            "experience, so the fit is weak."), "gaps": ["Healthcare data experience"]},
        "expect_bad": {"decision": True, "score_fit": True},
    },
]

JUDGES = {"decision": ev.judge_decision, "score_fit": ev.judge_score_fit}

if __name__ == "__main__":
    rows = []
    for i, b in enumerate(BREAKS):
        print(f"[{i + 1}/{len(BREAKS)}] {b['name']} (from {b['from']})")
        base = ANSWERS[b["from"]]
        run = {"decision": base["decision"], "fit_score": base["fit_score"],
               "fit_reason": base["fit_reason"], "gaps": base["gaps"], **b["change"]}
        row = {"name": b["name"], "from": b["from"], "change": b["change"], "expect_bad": b["expect_bad"]}
        for key, fn in JUDGES.items():
            row[key], row[key + "_reasoning"], row[key + "_model"] = fn(GOLDEN[b["from"]], run)
        rows.append(row)

    used = sorted({r[k + "_model"] or "none" for r in rows for k in JUDGES})
    print("\n=== PLANTED ERRORS ===")
    print(f"Judge model(s): {', '.join(used)}")
    print(f"{'#':<3}{'break':<50}{'decision judge':<22}{'score-fit judge':<22}")
    for i, r in enumerate(rows):
        cell = lambda k: f"{r[k] or '-'} ({'should be bad' if r['expect_bad'][k] else 'control'})"
        print(f"{i + 1:<3}{r['name']:<50}{cell('decision'):<22}{cell('score_fit'):<22}")

    for mark in (5, 4):
        print(f"\nPass mark {mark} (a judge score below {mark} = marked bad):")
        for key, title in (("decision", "Decision judge"), ("score_fit", "Score-fit judge")):
            planted = [r for r in rows if r["expect_bad"][key]]
            controls = [r for r in rows if not r["expect_bad"][key]]
            caught = sum(r[key] is not None and r[key] < mark for r in planted)
            kept = sum(r[key] is not None and r[key] >= mark for r in controls)
            print(f"  {title:<16}: caught {caught}/{len(planted)} planted errors; "
                  f"controls left good {kept}/{len(controls)}")

    print("\nJudge reasoning:")
    for i, r in enumerate(rows):
        for key in JUDGES:
            print(f"  #{i + 1} {key} = {r[key]}: {r[key + '_reasoning'][:240]}")

    (HERE / "plant_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nFull results saved to {HERE / 'plant_results.json'}")
