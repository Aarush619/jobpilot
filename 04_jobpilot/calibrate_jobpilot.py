"""
Calibrate the JobPilot judges: how often do they agree with your own grades?

human_labels.json holds JobPilot's answers for the four test jobs, frozen from one
complete run, plus the good / bad grades you give them by hand. This script asks the
two judges to grade those SAME frozen answers again, so any change in agreement comes
from the judges, not from JobPilot answering differently.

It checks each judge against your grades separately:
  - decision judge  vs your decision_label   (the final go / no-go and its reason)
  - score-fit judge vs your score_fit_label  (the score_fit step's number and reason)

Metrics (the same as the weather judge's calibration):
- Agreement: % of answers where the judge and you give the same label.
- Bad answers caught: of the answers you called bad, how many the judge flagged too.
- Cohen's kappa: agreement corrected for chance. 0 = no better than guessing, 1 = perfect.
With only four answers, one disagreement moves these numbers a lot, so read them
as a first look, not a verdict.

Run:   python 04_jobpilot/calibrate_jobpilot.py
Cost:  8 judge calls, no agent calls
"""

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
LABELS = HERE / "human_labels.json"


def kappa(human, judge):
    n = len(human)
    p_obs = sum(h == j for h, j in zip(human, judge)) / n
    p_chance = sum((human.count(lbl) / n) * (judge.count(lbl) / n) for lbl in ("good", "bad"))
    return None if p_chance == 1 else (p_obs - p_chance) / (1 - p_chance)  # None: every label the same


def report(name, human, judge):
    n = len(human)
    agree = sum(h == j for h, j in zip(human, judge))
    bad_total = human.count("bad")
    bad_caught = sum(h == j == "bad" for h, j in zip(human, judge))
    false_alarms = sum(h == "good" and j == "bad" for h, j in zip(human, judge))
    print(f"\n{name}")
    print(f"  Agreement          : {agree}/{n} ({100 * agree / n:.0f}%)")
    print(f"  Bad answers caught : {bad_caught}/{bad_total}")
    print(f"  False alarms       : {false_alarms}  (you said good, judge said bad)")
    k = kappa(human, judge)
    print(f"  Cohen's kappa      : {'n/a (every label is the same)' if k is None else f'{k:.2f}'}")


def check_labels(cases):
    """Stop early, before any judge call, if a label is missing or misspelt."""
    problems = []
    for c in cases:
        for key in ("decision_label", "score_fit_label"):
            if c.get(key) not in ("good", "bad"):
                problems.append(f"{c['id']}: {key} is {c.get(key)!r}")
    if problems:
        print("Not every answer has a label yet, so there is nothing to compare.")
        print('Each label must be "good" or "bad":')
        for p in problems:
            print(f"  - {p}")
        sys.exit(0)  # not an error: labelling just isn't finished


if __name__ == "__main__":
    if not LABELS.exists():
        print(f"{LABELS.name} doesn't exist yet. Run eval_jobpilot.py once to create it.")
        sys.exit(0)
    cases = json.loads(LABELS.read_text())["cases"]
    check_labels(cases)

    # Only now load the eval (and its judge), so an unfinished label file costs nothing.
    spec = importlib.util.spec_from_file_location("eval_jobpilot", HERE / "eval_jobpilot.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    golden = {g["id"]: g for g in ev.GOLDEN}

    rows = []
    for i, item in enumerate(cases):
        print(f"[{i + 1}/{len(cases)}] {item['id']}")
        case = golden[item["id"]]
        run = {"decision": item["decision"], "fit_score": item["fit_score"],
               "fit_reason": item["fit_reason"], "gaps": item["gaps"]}
        row = dict(item)
        for name, fn in (("decision_judge", ev.judge_decision), ("score_fit_judge", ev.judge_score_fit)):
            row[name + "_now"], row[name + "_reasoning_now"], row[name + "_model_now"] = fn(case, run)
        rows.append(row)

    used = sorted({r[k] or "none" for r in rows for k in ("decision_judge_model_now", "score_fit_judge_model_now")})
    print("\n=== JUDGES vs YOUR GRADES ===")
    print(f"Judge model(s): {', '.join(used)}")
    if used != [ev.JUDGE_MODEL]:
        print(f"  Note: not every grade came from {ev.JUDGE_MODEL}, the first-choice judge,")
        print("  so these numbers mix judges.")
    print(f"{'case':<15}{'you: decision':<15}{'judge':<7}{'you: step':<11}{'judge':<7}")
    for r in rows:
        print(f"{r['id']:<15}{r['decision_label']:<15}{str(r['decision_judge_now'] or '-'):<7}"
              f"{r['score_fit_label']:<11}{str(r['score_fit_judge_now'] or '-'):<7}")

    for judge_key, label_key, title in (("decision_judge_now", "decision_label", "DECISION JUDGE"),
                                        ("score_fit_judge_now", "score_fit_label", "SCORE-FIT JUDGE")):
        human = [r[label_key] for r in rows]
        for threshold in (4, 5):  # where should the line between good and bad scores be? check both
            judge = ["good" if (r[judge_key] or 0) >= threshold else "bad" for r in rows]
            report(f"{title}, 'good' = score >= {threshold}", human, judge)

    print("\nDisagreements at 'good' = score >= 4 (judge reasoning):")
    for judge_key, label_key in (("decision_judge", "decision_label"), ("score_fit_judge", "score_fit_label")):
        for r in rows:
            judge_good = (r[judge_key + "_now"] or 0) >= 4
            if judge_good != (r[label_key] == "good"):
                print(f"  {r['id']} {judge_key}: you={r[label_key]} judge={r[judge_key + '_now']}: "
                      f"{r[judge_key + '_reasoning_now'][:220]}")

    (HERE / "calibration.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nFull results saved to {HERE / 'calibration.json'}")
