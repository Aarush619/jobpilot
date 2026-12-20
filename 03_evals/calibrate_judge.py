"""
Calibrate the judge: how often does it agree with a human?

human_labels.json holds 12 agent answers that Aarush labelled good/bad by hand.
This script re-grades those SAME answers with the current judge and rubric, so
any change in agreement comes from the judge, not from the agent answering differently.

Metrics:
- Agreement: % of answers where judge and human give the same label.
  Misleading on its own: with 10 good and 2 bad, a judge that says "good" to
  everything already scores 83%.
- Bad answers caught: of the answers the human called bad, how many the judge
  also flagged. This is what a judge is FOR.
- Cohen's kappa: agreement corrected for chance. 0 = no better than guessing,
  1 = perfect. Above ~0.6 is usually considered good.

These numbers describe ONE judge model. The eval's judge can fail over to other
models when one runs out of daily quota (see judge.py), so this script prints which
model graded each answer. The kappa in the README is for the Qwen judge only.

Run:  python 03_evals/calibrate_judge.py
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent

# Reuse the exact judge and rubric from the eval, so we calibrate what we actually run.
spec = importlib.util.spec_from_file_location("eval_weather", HERE / "eval_weather.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def kappa(human, judge):
    n = len(human)
    p_obs = sum(h == j for h, j in zip(human, judge)) / n
    p_chance = sum(
        (human.count(lbl) / n) * (judge.count(lbl) / n) for lbl in ("good", "bad")
    )
    return 0.0 if p_chance == 1 else (p_obs - p_chance) / (1 - p_chance)


def report(name, human, judge):
    n = len(human)
    agree = sum(h == j for h, j in zip(human, judge))
    bad_total = human.count("bad")
    bad_caught = sum(h == j == "bad" for h, j in zip(human, judge))
    false_alarms = sum(h == "good" and j == "bad" for h, j in zip(human, judge))
    print(f"\n{name}")
    print(f"  Agreement          : {agree}/{n} ({100 * agree / n:.0f}%)")
    print(f"  Bad answers caught : {bad_caught}/{bad_total}")
    print(f"  False alarms       : {false_alarms}  (human said good, judge said bad)")
    print(f"  Cohen's kappa      : {kappa(human, judge):.2f}")


if __name__ == "__main__":
    labelled = json.loads((HERE / "human_labels.json").read_text())
    rows = []
    for item in labelled:
        print(f"[{item['id']}/{len(labelled)}] {item['q']}")
        case = {"q": item["q"], "good": item["good"]}
        run = {"tool_results": item["tool_results"], "answer": item["answer"]}
        score, reasoning, used = ev.judge_pointwise(case, run)
        rows.append({**item, "judge_score_now": score, "judge_reasoning_now": reasoning,
                     "judge_model_now": used})

    human = [r["human_label"] for r in rows]
    used = sorted({r["judge_model_now"] or "none" for r in rows})
    print("\n=== JUDGE vs HUMAN ===")
    print(f"Judge model(s): {', '.join(used)}")
    if used != [ev.JUDGE_MODEL]:
        print(f"  Note: not all answers were graded by {ev.JUDGE_MODEL}, the first-choice judge.")
        print("  These numbers are for the judge(s) above, and a mix of judges muddies them.")
    print(f"{'#':<4}{'human':<7}{'judge':<7}question")
    for r in rows:
        print(f"{r['id']:<4}{r['human_label']:<7}{str(r['judge_score_now'] or '-'):<7}{r['q']}")

    # Where should the line between "good" and "bad" scores be? Check both.
    for threshold in (4, 5):
        judge = ["good" if (r["judge_score_now"] or 0) >= threshold else "bad" for r in rows]
        report(f"Judge 'good' = score >= {threshold}", human, judge)

    print("\nDisagreements (judge reasoning):")
    for r in rows:
        judge_good = (r["judge_score_now"] or 0) >= 5
        if judge_good != (r["human_label"] == "good"):
            print(f"  #{r['id']} human={r['human_label']} judge={r['judge_score_now']}: "
                  f"{r['judge_reasoning_now'][:220]}")

    (HERE / "calibration.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
