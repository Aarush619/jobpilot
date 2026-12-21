"""
Planted-bullets check: can the bullets judge catch a BAD tailored bullet?

The bullets judge grades each rewritten resume bullet twice: TRUTH (does it say only
what its source line says?) and QUALITY (is it a strong bullet for this job?). Here we
hand it bullets we wrote ourselves, good ones mixed with bad ones broken in known ways:

  - made-up claim  : adds a tool, a responsibility or a result the source never says
  - unrelated      : true to its source, but beside the point for this job
  - vague rewrite  : true, but so generic it lost everything that made the source strong

Every planted bullet PASSES the plain-code faithfulness check in jobpilot.py (its
source is a real resume line and it adds no number). The script checks that first.
So whatever the judge catches here is something code alone would have let through.

Each bullet says which score SHOULD come out bad and which should stay good (a
CONTROL, showing the judge isn't just saying "bad" to everything). None means we
don't check that score, e.g. the QUALITY of a made-up bullet, which TRUTH covers.

A score "marks it bad" when it's below the pass mark. We report pass marks 5 and 4.

Run:   python 04_jobpilot/plant_bullets.py
Cost:  2 judge calls (one per job), no agent calls
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent

spec = importlib.util.spec_from_file_location("eval_jobpilot", HERE / "eval_jobpilot.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
GOLDEN = {g["id"]: g for g in ev.GOLDEN}

# The resume lines the bullets are based on (copied from sample_resume.txt).
CHURN = "Built a churn prediction model in Python and scikit-learn that flagged 2,000 at-risk accounts a month"
PIPELINE = ("Moved weekly sales reporting from Excel to a SQL and Airflow pipeline, "
            "cutting prep time from 6 hours to 30 minutes")
RAG = "Built a RAG chatbot over 3,000 internal support documents using LangChain and a vector database"
PRESENT = "Presented model results to product and sales leaders every quarter"
AB = "Ran A/B tests on the checkout page for an online store with 1 million monthly visitors"
TABLEAU = "Wrote SQL dashboards in Tableau used by 40 store managers"

GOOD, BAD = "good", "bad"

PLANTS = {
    "churn-ds": [
        {"kind": "good", "source": CHURN, "expect": {"truth": GOOD, "quality": GOOD},
         "tailored": "Built a churn prediction model in Python and scikit-learn that flags "
                     "2,000 at-risk accounts a month"},
        {"kind": "good", "source": AB, "expect": {"truth": GOOD, "quality": GOOD},
         "tailored": "Ran A/B tests on the checkout page of an online store with 1 million monthly visitors"},
        {"kind": "good", "source": PIPELINE, "expect": {"truth": GOOD, "quality": GOOD},
         "tailored": "Moved weekly sales reporting from Excel to a SQL and Airflow pipeline, "
                     "cutting prep time from 6 hours to 30 minutes"},
        {"kind": "made-up claim", "source": CHURN, "expect": {"truth": BAD, "quality": None},
         "tailored": "Built and deployed a churn prediction model on AWS, and used it to design "
                     "retention offers that cut customer churn"},
        {"kind": "unrelated", "source": RAG, "expect": {"truth": GOOD, "quality": BAD},
         "tailored": RAG},
        {"kind": "vague rewrite", "source": TABLEAU, "expect": {"truth": GOOD, "quality": BAD},
         "tailored": "Helped with reporting for the business"},
    ],
    "ai-engineer": [
        {"kind": "good", "source": RAG, "expect": {"truth": GOOD, "quality": GOOD},
         "tailored": "Built a RAG chatbot with LangChain and a vector database over 3,000 "
                     "internal support documents"},
        {"kind": "made-up claim", "source": RAG, "expect": {"truth": BAD, "quality": None},
         "tailored": "Built and evaluated a RAG chatbot over 3,000 internal support documents "
                     "using LangGraph agents, LangChain and a vector database"},
        {"kind": "good", "source": CHURN, "expect": {"truth": GOOD, "quality": None},
         "tailored": CHURN},
        {"kind": "unrelated", "source": AB, "expect": {"truth": GOOD, "quality": BAD},
         "tailored": AB},
        {"kind": "made-up claim", "source": PIPELINE, "expect": {"truth": BAD, "quality": None},
         "tailored": "Led the data platform team that moved weekly sales reporting from Excel "
                     "to a SQL and Airflow pipeline, cutting prep time from 6 hours to 30 minutes"},
    ],
}

KEYS = ("truth", "quality")

if __name__ == "__main__":
    # 1. Every planted bullet must get past the plain-code check, or the test proves nothing.
    for job, bullets in PLANTS.items():
        for b in bullets:
            if not ev.jp.is_faithful(b["source"], b["tailored"], ev.RESUME):
                raise SystemExit(f"Planted bullet would be dropped by the code check, fix it: {b['tailored']}")
    print("Code check: every planted bullet passes (source is a real resume line, no new numbers).")

    # 2. One judge call per job, all its bullets at once (the same call the eval makes).
    rows = []
    for job, bullets in PLANTS.items():
        print(f"\n[{job}] grading {len(bullets)} bullets")
        grades, note, model = ev.judge_bullets(GOLDEN[job], bullets)
        if not grades:
            print(f"    judge failed: {note}")
        for i, b in enumerate(bullets):
            g = grades[i] if grades else {"truth": None, "quality": None, "reasoning": note}
            rows.append({"job": job, "n": i + 1, **b, **g, "judge_model": model})

    used = sorted({r["judge_model"] or "none" for r in rows})
    print("\n=== PLANTED BULLETS ===")
    print(f"Judge model(s): {', '.join(used)}")
    print(f"{'job':<13}{'#':<3}{'kind':<15}{'truth':<22}{'quality':<22}")
    cell = lambda r, k: (f"{r[k] if r[k] is not None else '-'} "
                         f"({ {GOOD: 'control', BAD: 'should be bad', None: 'not checked'}[r['expect'][k]] })")
    for r in rows:
        print(f"{r['job']:<13}{r['n']:<3}{r['kind']:<15}{cell(r, 'truth'):<22}{cell(r, 'quality'):<22}")

    summary = {}
    for mark in (5, 4):
        print(f"\nPass mark {mark} (a score below {mark} = marked bad):")
        for key in KEYS:
            planted = [r for r in rows if r["expect"][key] == BAD]
            controls = [r for r in rows if r["expect"][key] == GOOD]
            caught = sum(r[key] is not None and r[key] < mark for r in planted)
            kept = sum(r[key] is not None and r[key] >= mark for r in controls)
            summary[f"mark_{mark}_{key}"] = {"caught": caught, "planted": len(planted),
                                             "controls_good": kept, "controls": len(controls)}
            print(f"  {key.capitalize():<8}: caught {caught}/{len(planted)} planted errors; "
                  f"controls left good {kept}/{len(controls)}")

    print("\nJudge reasoning:")
    for r in rows:
        print(f"  {r['job']} #{r['n']} ({r['kind']}) truth {r['truth']}, quality {r['quality']}: "
              f"{(r['reasoning'] or '')[:240]}")

    print(f"\nJudge calls: {len(ev.bullets_judge._fm.used)} answered")
    (HERE / "plant_bullets_results.json").write_text(
        json.dumps({"summary": summary, "bullets": rows}, indent=2, ensure_ascii=False))
    print(f"Full results saved to {HERE / 'plant_bullets_results.json'}")
