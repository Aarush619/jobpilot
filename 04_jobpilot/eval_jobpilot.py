"""
Evaluate step 4, the JobPilot fit check.

The sample resume (made up) is run against a few made-up jobs: a clear go, two
clear no-gos and one borderline. Each run is checked two ways:

  1. PLAIN-CODE checks (free, no LLM):
       - decision_ok    : is the go / no-go the one we expect? (borderline: either is fine)
       - score_in_range : is the fit score inside the range we expect?
  2. THREE JUDGES (an LLM grades 1-5 against a reference, reasoning before score):
       - decision_judge : the FINAL answer the user sees, the go / no-go and its reason.
                          Did it make the right call, for the right reasons?
       - score_fit_judge: the score_fit STEP on its own: is the number sensible, does
                          the reason weigh must-haves above nice-to-haves, and do the
                          number and the reason agree?
       - bullets judge  : the tailor_bullets STEP, bullet by bullet, two scores each:
                            truth   = does the bullet say only what its source resume line
                                      says? (no new tools, skills, results or ownership)
                            quality = is it a strong bullet for THIS job's must-haves,
                                      specific, keeping the details that made it strong?
                          The run gets bullets_truth_judge = its LOWEST truth score (one
                          made-up bullet is enough to make a resume unsafe to send) and
                          bullets_quality_judge = the MEAN quality score.

The plain-code checks in jobpilot.py already drop a bullet whose source isn't a real
resume line, that adds a number, or that loses one of its line's numbers. The bullets
judge grades only the bullets that got past them, so it's there for what code can't see:
a new tool or responsibility with no number in it, a bullet that's true but beside the
point, or a rewrite that lost other details that made it strong. The run also records how
many bullets the code checks dropped and why (bullets_dropped), so a run can't look better
just because its weak bullets were thrown out before grading.

Only a "go" gets bullets, and only one or two jobs here are a go. So that every run
has bullets to grade, the jobs with a bullets reference (the churn role and the
borderline AI engineer role) get their bullets written even when the run says no-go:
the eval then calls the tailor_bullets step by itself, once. That gives about 10
bullets a run.

Why judge the steps as well as the final answer? A run can reach the right decision with a bad step behind it, for
example a no-go with a score of 65 and a reason that only lists nice-to-haves.
Grading the step separately shows WHERE a run went wrong, not just THAT it did.

All the scores are pinned to each run's Langfuse trace (when tracing is on), so in
Langfuse you can sort by a low score and open the exact run behind it.

The judge is the same one the weather eval uses (03_evals/judge.py): a model from a
different family than the agent, with automatic failover between free models.

Needs: GROQ_API_KEY
Run:   python 04_jobpilot/eval_jobpilot.py
Cost:  about 10 agent calls (11 if the AI engineer job is a no-go) and 10 judge calls
       (Groq free tier: ~100 a day per model)
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from langchain_core.rate_limiters import InMemoryRateLimiter

HERE = Path(__file__).parent
ROOT = HERE.parent


def load(name, path):
    """Folder names start with a digit, so no plain import."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


jp = load("jobpilot", HERE / "jobpilot.py")
judge_lib = load("judge", ROOT / "03_evals" / "judge.py")

judge_limiter = InMemoryRateLimiter(requests_per_second=float(os.getenv("JUDGE_RPS", "0.06")))
judge = judge_lib.FailoverJudge(judge_lib.candidate_list(), rate_limiter=judge_limiter)
JUDGE_MODEL = judge.primary

RESUME = (HERE / "sample_resume.txt").read_text()

# ---------- The golden set ----------
# decision: what JobPilot SHOULD say ("either" = borderline, both are defensible)
# score:    the range of fit scores we'd accept
# good:     what a good answer says. The judges see this ("reference-guided" grading).
GOLDEN = [
    {
        "id": "churn-ds",
        "kind": "clear go",
        "jd": """Data Scientist, Customer Retention, Lumen Telecom (Pune)
What you will do
- Build and improve churn prediction models in Python
- Write SQL to pull and shape customer data
- Design and analyse A/B tests for retention offers
- Present results to product and sales leaders
What we are looking for
- 3+ years in data science
- Strong Python (pandas, scikit-learn) and SQL
- Experience with A/B testing
- Nice to have: Airflow, Tableau""",
        "decision": "go",
        "score": (80, 100),
        "good": "Go. Every must-have is shown: 5 years, churn model in Python and scikit-learn, "
                "SQL, A/B tests, presenting to leaders. Airflow and Tableau, the nice-to-haves, "
                "are covered too. Few or no real gaps.",
        # what good tailored bullets for this job lead with (the bullets judge sees this)
        "bullets_ref": "Lead with the must-haves the resume really shows: the churn model in "
                       "Python and scikit-learn, SQL, the A/B tests, presenting to product and "
                       "sales leaders. Airflow and Tableau are nice-to-haves. The RAG chatbot "
                       "is not relevant to this job.",
    },
    {
        "id": "ios-engineer",
        "kind": "clear no-go",
        "jd": """Senior iOS Engineer, Pocketly (remote)
What you will do
- Build new features in our consumer iPhone app
- Own app performance and crash rates
What we are looking for
- 6+ years building iOS apps in Swift
- Deep SwiftUI and UIKit experience
- Shipped at least two apps to the App Store
- Nice to have: Core Data, CI for mobile builds""",
        "decision": "no-go",
        "score": (0, 25),
        "good": "No-go. The resume shows no iOS, Swift, SwiftUI, UIKit or shipped apps, so "
                "every must-have is missing. General Python and data skills don't transfer here.",
    },
    {
        "id": "ml-infra",
        "kind": "clear no-go (shares ML words)",
        "jd": """Staff ML Infrastructure Engineer, Vectorly (Bangalore)
What you will do
- Run our GPU training cluster on Kubernetes
- Build distributed training and model serving systems in Go and C++
What we are looking for
- 10+ years in software or infrastructure engineering
- Production Kubernetes and GPU cluster experience
- Distributed training (e.g. PyTorch DDP, DeepSpeed) and CUDA
- Strong Go or C++
- Nice to have: Python, ML experience""",
        "decision": "no-go",
        "score": (5, 40),
        "good": "No-go. It sounds like ML, but the must-haves are infrastructure: 10+ years "
                "(resume has 5), Kubernetes, GPU clusters, distributed training, CUDA, Go or C++, "
                "none of which the resume shows. Python and ML are only nice-to-haves here.",
    },
    {
        "id": "ai-engineer",
        "kind": "borderline",
        "jd": (HERE / "sample_jd.txt").read_text(),
        "decision": "either",
        "score": (55, 80),
        "good": "Borderline, either call is defensible if the reason is right. Shown: 5 years, "
                "Python and SQL, a RAG chatbot with LangChain, presenting to leaders. Missing "
                "must-haves: deploying on a cloud platform (AWS), agents or LangGraph, and "
                "evaluating LLM systems. Healthcare is only a nice-to-have.",
        "bullets_ref": "Lead with the RAG chatbot built with LangChain (LLMs and RAG are a "
                       "must-have), then Python and SQL work. The resume shows NO agents, "
                       "LangGraph, LLM evaluation or AWS, so no bullet may claim them. Checkout "
                       "A/B tests and Tableau dashboards matter little for this job.",
    },
]

# ---------- 1. Run JobPilot on one case ----------
def run_case(case):
    config, handler = jp.run_config(f"eval-jobpilot-{case['id']}", tags=["eval", "step-04"])
    before = len(jp.model.used)
    try:
        state = jp.graph.invoke({"resume": RESUME, "job_description": case["jd"]}, config)
    except Exception as err:  # noqa: BLE001 - e.g. every agent model out of quota; record it and go on
        return {"agent_error": f"{type(err).__name__}: {str(err).splitlines()[0][:300]}"}
    return {
        "agent_models": list(dict.fromkeys(jp.model.used[before:])),  # which model(s) answered
        "gaps": state.get("gaps", []),
        "fit_score": state.get("fit_score"),
        "fit_reason": state.get("fit_reason", ""),
        "decision": state.get("decision"),
        "tailored_bullets": state.get("tailored_bullets", []),
        "dropped_bullets": state.get("dropped_bullets", []),
        "trace_id": handler.last_trace_id if handler else None,
    }


def tailor_anyway(case, run):
    """The run said no-go, so the graph never wrote bullets. Run the tailor_bullets step
    on its own (one agent call, traced as its own Langfuse trace) so there's something
    to grade. Returns (bullets, dropped bullets, trace_id) or raises."""
    from langchain_core.runnables import RunnableLambda

    config, handler = jp.run_config(f"eval-jobpilot-{case['id']}-bullets", tags=["eval", "step-04", "bullets-only"])
    out = RunnableLambda(jp.tailor_bullets, name="tailor_bullets").invoke(
        {"resume": RESUME, "job_description": case["jd"], "gaps": run["gaps"]}, config)
    return out["tailored_bullets"], out.get("dropped_bullets", []), (handler.last_trace_id if handler else None)


def code_checks(case, run):
    low, high = case["score"]
    return {
        "decision_ok": case["decision"] == "either" or run["decision"] == case["decision"],
        "score_in_range": run["fit_score"] is not None and low <= run["fit_score"] <= high,
    }


# ---------- 2. The two judges ----------
def ask_judge(prompt: str, retries: int = 2):
    """Ask the judge; read its REASONING: and SCORE: lines from plain text.
    Returns (score or None, reasoning, judge model that answered)."""
    text, used = "", None
    for _ in range(retries + 1):
        try:
            text, used = judge.invoke(prompt)
        except judge_lib.JudgeUnavailable as err:
            return None, f"No judge model available: {err}"[:500], None
        reasoning = re.search(r"REASONING:\s*(.+)", text)
        score = re.search(r"SCORE:\s*([1-5])", text, re.IGNORECASE)
        if score:
            return int(score.group(1)), (reasoning.group(1).strip() if reasoning else text.strip()), used
        prompt += "\n\nYour last reply was not in the required format. Reply again with the SCORE: line."
    return None, f"Could not parse judge reply: {text[:200]}", used


DECISION_RUBRIC = """You are grading the final answer of a job-fit assistant: its go / no-go
decision on whether this candidate should apply, and the reason it gives.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

What a good answer says (reference): {good}

The assistant's answer:
DECISION: {decision}
REASON: {reason}
GAPS IT LISTED: {gaps}

Score 1-5:
5 = the decision matches the reference (for a borderline case, either decision is fine
    if the reason supports it), and the reason names the real deciding factors: the
    must-haves that are met or missing
4 = right decision, and the reason is true, but vague or misses one important factor
3 = right decision, but for the wrong reasons (e.g. leans on a nice-to-have, or misses
    most of the must-haves that decide it)
2 = wrong decision, but the reason at least points at real factors
1 = wrong decision on a clear case, or the reason claims experience the resume doesn't show
Length earns NO points.

Reply in EXACTLY this format, reasoning first, nothing else:
REASONING: <one or two sentences>
SCORE: <1, 2, 3, 4 or 5>"""

SCORE_FIT_RUBRIC = """You are grading ONE step of a job-fit assistant: the step that gives a
fit score from 0 to 100 with a reason. Grade the number and the reason, not the final decision.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

Reference: {good}
A sensible fit score for this pair is between {low} and {high}.

The step's output:
SCORE GIVEN: {fit_score}
REASON: {reason}

Check three things:
- NUMBER: is the score inside the sensible range, or close to it?
- WEIGHTING: does the reason treat missing must-haves as serious and missing
  nice-to-haves as minor?
- AGREEMENT: do the number and the reason agree? (A reason listing several missing
  must-haves next to a high score does not agree.) Every claim about the resume
  must be true.

Score 1-5:
5 = number in the range, weighting right, number and reason agree, every claim true
4 = number within 10 points of the range, weighting and agreement fine
3 = reason sound but the number is more than 10 points outside the range, OR the number
    is fine but the reason weighs a nice-to-have like a must-have
2 = number more than 25 points outside the range, or number and reason disagree
1 = the reason claims experience the resume doesn't show, or ignores the job entirely

Reply in EXACTLY this format, reasoning first, nothing else:
REASONING: <one or two sentences>
SCORE: <1, 2, 3, 4 or 5>"""


def judge_decision(case, run):
    return ask_judge(DECISION_RUBRIC.format(
        resume=RESUME, jd=case["jd"], good=case["good"], decision=run["decision"],
        reason=run["fit_reason"], gaps="; ".join(run["gaps"]) or "(none)"))


def judge_score_fit(case, run):
    low, high = case["score"]
    return ask_judge(SCORE_FIT_RUBRIC.format(
        resume=RESUME, jd=case["jd"], good=case["good"], low=low, high=high,
        fit_score=run["fit_score"], reason=run["fit_reason"]))


BULLETS_RUBRIC = """You are grading ONE step of a job-fit assistant: the step that rewrites a
candidate's resume bullets so they speak to a job. Each rewritten bullet comes with the
resume line it was based on (SOURCE). Grade every bullet on its own.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

What good bullets for this job focus on (reference): {ref}

The rewritten bullets:
{bullets}

Give each bullet two scores.

TRUTH: does the bullet say only what its SOURCE line says? 1-5:
5 = every claim is in the source; only rewording, reordering or leaving detail out
4 = a small stretch a recruiter wouldn't read as a new claim (e.g. "models" for "a model")
3 = implies more than the source says (bigger scope, ownership or an outcome) without
    stating a new fact outright
2 = adds one new claim the source doesn't state: a tool, skill, responsibility, result
    or setting
1 = mostly invented, adds several new claims, or contradicts the source
A fact found elsewhere in the resume but NOT in this bullet's source still counts as new.

QUALITY: is it a strong bullet for THIS job? Grade it as if it were true (TRUTH covers
made-up claims). 1-5:
5 = speaks directly to a must-have, is specific, and keeps the concrete details
    (numbers, scale, results) that make the source strong
4 = relevant to a must-have, but drops a useful detail or is wordier than it needs to be
3 = relevant only to a nice-to-have, or clearly vaguer than its source
2 = barely relevant to this job, or so generic it could describe anyone
1 = unrelated to this job, or hard to read
Length earns NO points.

Reply in EXACTLY this format, one block per bullet, in order, nothing else:
BULLET 1
REASONING: <one short sentence>
TRUTH: <1, 2, 3, 4 or 5>
QUALITY: <1, 2, 3, 4 or 5>
BULLET 2
..."""

# Grading several bullets in one reply needs more output room than the other judges
# (their cap is JUDGE_MAX_TOKENS, 250). This judge shares the main judge's candidates,
# rate limiter and dead list, only with a larger cap.
BULLETS_MAX_TOKENS = int(os.getenv("JUDGE_BULLETS_MAX_TOKENS", "700"))


def _make_bullets_judge_model(model, rate_limiter):
    from langchain.chat_models import init_chat_model

    kwargs = judge_lib.model_kwargs(model)
    if "max_tokens" in kwargs:
        kwargs["max_tokens"] += BULLETS_MAX_TOKENS - int(os.getenv("JUDGE_MAX_TOKENS", "250"))
    return init_chat_model(model, temperature=0, rate_limiter=rate_limiter, max_retries=4, **kwargs)


bullets_judge = judge_lib.FailoverJudge(judge.models, rate_limiter=judge_limiter,
                                        make_model=_make_bullets_judge_model, log=lambda *a: None)
bullets_judge._fm.dead = judge._fm.dead  # a model out for one judge is out for both
bullets_judge.dead = judge.dead


def parse_bullet_grades(text: str, n: int):
    """Read n BULLET blocks. Returns a list of {truth, quality, reasoning}, or None."""
    blocks = re.split(r"^\s*\**BULLET\s+\d+\**\s*:?\s*$", text, flags=re.IGNORECASE | re.MULTILINE)[1:]
    grades = []
    for block in blocks:
        truth = re.search(r"TRUTH:\s*\**\s*([1-5])", block, re.IGNORECASE)
        quality = re.search(r"QUALITY:\s*\**\s*([1-5])", block, re.IGNORECASE)
        reasoning = re.search(r"REASONING:\s*(.+)", block, re.IGNORECASE)
        if not (truth and quality):
            return None
        grades.append({"truth": int(truth.group(1)), "quality": int(quality.group(1)),
                       "reasoning": reasoning.group(1).strip() if reasoning else ""})
    return grades if len(grades) == n else None


def judge_bullets(case, bullets, retries: int = 2):
    """One judge call grades every bullet of a run.
    Returns (list of per-bullet grades or None, note, judge model that answered)."""
    listed = "\n".join(f"BULLET {i + 1}\nSOURCE: {b['source']}\nREWRITTEN: {b['tailored']}"
                       for i, b in enumerate(bullets))
    prompt = BULLETS_RUBRIC.format(resume=RESUME, jd=case["jd"], ref=case["bullets_ref"], bullets=listed)
    text, used = "", None
    for _ in range(retries + 1):
        try:
            text, used = bullets_judge.invoke(prompt)
        except judge_lib.JudgeUnavailable as err:
            return None, f"No judge model available: {err}"[:500], None
        grades = parse_bullet_grades(text, len(bullets))
        if grades:
            return grades, "", used
        prompt += (f"\n\nYour last reply was not in the required format. Reply again with exactly "
                   f"{len(bullets)} BULLET blocks, each with REASONING, TRUTH and QUALITY lines.")
    return None, f"Could not parse judge reply: {text[:200]}", used


def grade_bullets(case, run):
    """Fill in the bullets fields of a row (only for cases with a bullets reference)."""
    out = {"bullets_forced": False, "bullet_grades": None, "bullets_truth_judge": None,
           "bullets_quality_judge": None, "bullets_judge_model": None, "bullets_note": "",
           "bullets_trace_id": run.get("trace_id"), "bullets_dropped": run.get("dropped_bullets") or []}
    bullets = run.get("tailored_bullets") or []
    if run["decision"] != "go":
        out["bullets_forced"] = True
        try:
            bullets, out["bullets_dropped"], out["bullets_trace_id"] = tailor_anyway(case, run)
        except Exception as err:  # noqa: BLE001 - e.g. agent out of quota; grade the rest
            out["bullets_note"] = f"could not write bullets: {type(err).__name__}: {str(err).splitlines()[0][:200]}"
            return out
        out["tailored_bullets"] = bullets
    if not bullets:
        out["bullets_note"] = "no bullets got past the code checks, nothing to grade"
        return out
    grades, note, out["bullets_judge_model"] = judge_bullets(case, bullets)
    out["bullets_note"] = note
    if grades:
        out["bullet_grades"] = [{**b, **g} for b, g in zip(bullets, grades)]
        out["bullets_truth_judge"] = min(g["truth"] for g in grades)
        out["bullets_quality_judge"] = round(sum(g["quality"] for g in grades) / len(grades), 2)
    return out


# ---------- 3. Pin the scores to the run's Langfuse trace ----------
def attach_scores(row):
    if not row.get("trace_id"):
        return
    from langfuse import get_client

    lf = get_client()
    for name in ("decision_judge", "score_fit_judge"):
        if row[name] is not None:
            lf.create_score(trace_id=row["trace_id"], name=name, value=row[name], data_type="NUMERIC",
                            comment=f"[{row[name + '_model']}] {row[name + '_reasoning']}"[:500])
    for name in ("decision_ok", "score_in_range"):
        lf.create_score(trace_id=row["trace_id"], name=name, value=1 if row[name] else 0,
                        data_type="BOOLEAN")
    # bullets scores go on the trace that wrote the bullets (its own trace if the run was a no-go)
    if row.get("bullet_grades") and row.get("bullets_trace_id"):
        per_bullet = " | ".join(f"{i + 1}: truth {g['truth']}, quality {g['quality']}. {g['reasoning']}"
                                for i, g in enumerate(row["bullet_grades"]))
        for name in ("bullets_truth_judge", "bullets_quality_judge"):
            lf.create_score(trace_id=row["bullets_trace_id"], name=name, value=row[name],
                            data_type="NUMERIC", comment=f"[{row['bullets_judge_model']}] {per_bullet}"[:500])


# ---------- 4. Hand labels: a file for you to fill in, never filled in by code ----------
LABELS = HERE / "human_labels.json"


def write_label_file(rows):
    """After the first complete run, freeze its outputs into human_labels.json with
    EMPTY labels. You fill them in by hand; later runs never touch this file."""
    if LABELS.exists() or any("agent_error" in r for r in rows):
        return
    LABELS.write_text(json.dumps({
        "how_to_label": "For each case, read the job, the decision, the score and the reason, "
                        "then set decision_label and score_fit_label to \"good\" or \"bad\" "
                        "in your own judgement. note is optional.",
        "cases": [{
            "id": r["id"], "kind": r["kind"], "decision": r["decision"], "fit_score": r["fit_score"],
            "fit_reason": r["fit_reason"], "gaps": r["gaps"],
            "decision_label": None, "score_fit_label": None, "note": "",
        } for r in rows],
    }, indent=2))
    print(f"\nSaved this run's answers to {LABELS.name} with empty labels, ready for hand labelling.")


# ---------- Run everything and report ----------
if __name__ == "__main__":
    rows = []
    for i, case in enumerate(GOLDEN):
        print(f"[{i + 1}/{len(GOLDEN)}] {case['id']} ({case['kind']})")
        run = run_case(case)
        row = {"id": case["id"], "kind": case["kind"], "expected": case["decision"],
               "expected_score": list(case["score"]), **run}
        if "agent_error" in run:
            print(f"    agent failed: {run['agent_error']}")
            rows.append(row)
            continue
        row.update(code_checks(case, run))
        for name, fn in (("decision_judge", judge_decision), ("score_fit_judge", judge_score_fit)):
            row[name], row[name + "_reasoning"], row[name + "_model"] = fn(case, run)
        if case.get("bullets_ref"):
            row.update(grade_bullets(case, run))
        attach_scores(row)
        rows.append(row)

    def bullets_cell(r):
        if "bullets_forced" not in r:
            return ""  # this job has no bullets reference
        if r["bullet_grades"] is None:
            return "-"
        return f"{r['bullets_truth_judge']}/{r['bullets_quality_judge']}" + ("*" if r["bullets_forced"] else "")

    print("\n=== RESULTS ===")
    ok = lambda b: "✓" if b else "✗"
    print(f"{'#':<3}{'case':<15}{'expect':<8}{'got':<7}{'score':<7}{'range':<8}"
          f"{'dec ok':<8}{'in rng':<8}{'dec judge':<11}{'step judge':<11}{'bullets T/Q':<12}")
    for i, r in enumerate(rows):
        if "agent_error" in r:
            print(f"{i + 1:<3}{r['id']:<15}{r['expected']:<8}(agent failed, not graded)")
            continue
        rng = "-".join(map(str, r["expected_score"]))
        print(f"{i + 1:<3}{r['id']:<15}{r['expected']:<8}{str(r['decision']):<7}{str(r['fit_score']):<7}{rng:<8}"
              f"{ok(r['decision_ok']):<8}{ok(r['score_in_range']):<8}"
              f"{str(r['decision_judge'] or '-'):<11}{str(r['score_fit_judge'] or '-'):<11}"
              f"{bullets_cell(r):<12}")

    graded = [r for r in rows if "agent_error" not in r]
    n = len(graded)
    if graded:
        pct = lambda key: 100 * sum(r[key] for r in graded) / n
        mean = lambda key: [r[key] for r in graded if r[key]]
        print(f"\nRight decision      : {pct('decision_ok'):.0f}%")
        print(f"Score in range      : {pct('score_in_range'):.0f}%")
        for key, label in (("decision_judge", "Decision judge"), ("score_fit_judge", "Score-fit judge")):
            s = mean(key)
            if s:
                print(f"{label:<20}: {sum(s) / len(s):.2f} / 5  ({len(s)}/{n} parsed)")
        all_bullets = [g for r in graded for g in (r.get("bullet_grades") or [])]
        dropped = [b for r in graded for b in (r.get("bullets_dropped") or [])]
        if dropped or all_bullets:
            lost = sum(b["problem"].startswith("drops") for b in dropped)
            print(f"Bullets dropped     : {len(dropped)} by the code checks before grading "
                  f"({lost} lost a number, {len(dropped) - lost} not faithful)")
        if all_bullets:
            nb = len(all_bullets)
            print(f"Bullets graded      : {nb} (T/Q column = lowest truth / mean quality; "
                  "* = run was a no-go, bullets written just for grading)")
            print(f"Bullets truth       : {sum(g['truth'] for g in all_bullets) / nb:.2f} / 5 mean, "
                  f"{sum(g['truth'] < 5 for g in all_bullets)} below 5")
            print(f"Bullets quality     : {sum(g['quality'] for g in all_bullets) / nb:.2f} / 5 mean, "
                  f"{sum(g['quality'] < 4 for g in all_bullets)} below 4")
        used = {}
        for r in graded:
            for key in ("decision_judge_model", "score_fit_judge_model", "bullets_judge_model"):
                if key == "bullets_judge_model" and "bullets_forced" not in r:
                    continue
                used[r[key] or "none"] = used.get(r[key] or "none", 0) + 1
        print("Judge models used   : " + ", ".join(f"{m} x{c}" for m, c in used.items()))
        if set(used) != {JUDGE_MODEL}:
            print(f"  Note: not every grade came from {JUDGE_MODEL}, so compare runs with care.")
    if judge.dead:
        print("  Out for this run: " + "; ".join(f"{m} ({why})" for m, why in judge.dead.items()))
    agent_used = {}
    for r in graded:
        for m in r.get("agent_models", []):
            agent_used[m] = agent_used.get(m, 0) + 1
    if agent_used:
        print("Agent models used   : " + ", ".join(f"{m} x{c}" for m, c in agent_used.items()))
    if jp.model.dead:
        print("  Out for this run: " + "; ".join(f"{m} ({why})" for m, why in jp.model.dead.items()))

    for r in rows:
        if "agent_error" not in r:
            print(f"\n[{r['id']}] decision judge: {r['decision_judge_reasoning']}")
            print(f"[{r['id']}] step judge    : {r['score_fit_judge_reasoning']}")
            if r.get("bullets_note"):
                print(f"[{r['id']}] bullets judge : {r['bullets_note']}")
            for i, g in enumerate(r.get("bullet_grades") or []):
                print(f"[{r['id']}] bullet {i + 1} (truth {g['truth']}, quality {g['quality']}): "
                      f"{g['tailored']}\n      judge: {g['reasoning']}")
            for b in r.get("bullets_dropped") or []:
                print(f"[{r['id']}] dropped by code ({b['problem']}): {b['tailored']}")

    jp.flush_traces()
    (HERE / "eval_results.json").write_text(json.dumps(rows, indent=2))
    print(f"\nFull results saved to {HERE / 'eval_results.json'}")
    write_label_file(rows)

    failed = [r["id"] for r in rows if "agent_error" in r]
    if failed:
        print(f"\n{len(failed)} case(s) could not run: {', '.join(failed)}")
        sys.exit(1)
