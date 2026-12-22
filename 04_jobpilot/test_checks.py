"""
Offline test for step 04's code checks on tailored bullets. No API calls, no key.

It checks that:
  - the rewrites from the Dec 21 eval run (results commit 96d3179), which stayed true but
    lost their numbers, are now thrown out by the numbers check
  - rewrites that keep every number pass, even when the wording changes ("6h" for "6 hours")
  - "2,000" and "2000" count as the same number
  - the faithfulness check still comes first (made-up source, added number)
  - tailor_bullets puts the only-relevant, keep-the-numbers and no-new-claims rules in its
    prompt, keeps the good bullets and records each dropped one with its reason (the model
    is faked)

Run:   python 04_jobpilot/test_checks.py
"""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "fake-key-for-offline-test")  # never used: the model is faked
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "MODELS", "MODEL"):
    os.environ.pop(key, None)

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("jobpilot", HERE / "jobpilot.py")
jp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jp)

RESUME = (HERE / "sample_resume.txt").read_text()
CHURN = "Built a churn prediction model in Python and scikit-learn that flagged 2,000 at-risk accounts a month"
PIPELINE = ("Moved weekly sales reporting from Excel to a SQL and Airflow pipeline, cutting prep time "
            "from 6 hours to 30 minutes")
AB = "Ran A/B tests on the checkout page for an online store with 1 million monthly visitors"
TABLEAU = "Wrote SQL dashboards in Tableau used by 40 store managers"
RAG = "Built a RAG chatbot over 3,000 internal support documents using LangChain and a vector database"
PRESENTED = "Presented model results to product and sales leaders every quarter"

failures = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


# 1. Rewrites the Dec 21 eval graded true (5) but weak, because each lost its numbers.
LOST = [
    (CHURN, "Built a churn prediction model in Python using scikit-learn", ["2,000"]),
    (PIPELINE, "Implemented a SQL and Airflow pipeline for weekly reporting", ["6", "30"]),
    (AB, "Ran A/B tests on an online checkout page", ["1"]),
    (TABLEAU, "Wrote SQL dashboards in Tableau", ["40"]),
    (RAG, "Built a retrieval-augmented generation chatbot using LangChain", ["3,000"]),
]
for source, tailored, lost in LOST:
    problem = jp.check_bullet(source, tailored, RESUME)
    check(problem is not None and problem.startswith("drops") and all(n in problem for n in lost),
          f"lost numbers caught: {tailored!r} -> {problem}")
    check(jp.is_faithful(source, tailored, RESUME), "  ...and it still counts as faithful (truth is fine)")

# 2. Rewrites that keep every number pass.
KEPT = [
    (CHURN, "Flagged 2,000 at-risk accounts a month with a churn model built in Python and scikit-learn"),
    (CHURN, "Flagged 2000 at-risk accounts a month with a Python and scikit-learn churn model"),
    (PIPELINE, "Cut weekly sales reporting prep from 6h to 30 min by moving it from Excel to SQL and Airflow"),
    (AB, "Ran checkout-page A/B tests for an online store with 1M monthly visitors"),
    (TABLEAU, "Built Tableau dashboards on SQL used by 40 store managers"),
    (PRESENTED, "Presented model results to product and sales leaders"),  # no number to keep
]
for source, tailored in KEPT:
    problem = jp.check_bullet(source, tailored, RESUME)
    check(problem is None, f"kept: {tailored!r}" + (f" (got: {problem})" if problem else ""))

# 3. The faithfulness check still runs first.
check(jp.check_bullet("Led a team of 12 engineers", "Led a team of 12 engineers", RESUME)
      == "its source is not a line in the resume", "a source that isn't in the resume is caught")
check((jp.check_bullet(CHURN, "Flagged 2,000 at-risk accounts a month, cutting churn 15%", RESUME) or "")
      .startswith("adds"), "an added number is caught as made up")
check((jp.check_bullet(TABLEAU, "Wrote dashboards for 400 store managers", RESUME) or "").startswith("adds"),
      "a changed number (40 -> 400) is caught as made up")


# 4. tailor_bullets with a fake model.
class FakeModel:
    def __init__(self, bullets):
        self.bullets, self.prompts = bullets, []

    def with_structured_output(self, schema):
        fake = self

        class View:
            def invoke(self, prompt):
                fake.prompts.append(prompt)
                return schema(bullets=[jp.TailoredBullet(source=s, tailored=t) for s, t in fake.bullets])
        return View()


jp.model = FakeModel([
    (CHURN, "Flagged 2,000 at-risk accounts a month with a churn model in Python and scikit-learn"),
    (PIPELINE, "Built a SQL and Airflow pipeline for weekly sales reporting"),  # lost 6 and 30
    (TABLEAU, "Wrote SQL dashboards in Tableau used by 40 store managers"),
])
out = jp.tailor_bullets({"resume": RESUME, "job_description": "Data scientist, churn models, SQL"})
check(jp.KEEP_NUMBERS_RULE in jp.model.prompts[0], "the prompt carries the keep-the-numbers rule")
check(jp.NO_NEW_CLAIMS_RULE in jp.model.prompts[0], "the prompt carries the no-new-claims rule")
check(jp.ONLY_RELEVANT_RULE in jp.model.prompts[0] and "Pick the bullets most relevant" not in jp.model.prompts[0],
      "the prompt asks only for bullets that show a job requirement, not a full list of 5")
check(all("requirement" in b for b in out["tailored_bullets"]), "each kept bullet carries the requirement it shows")
check(all(w in jp.NO_NEW_CLAIMS_RULE for w in ("showcasing", "production-grade", "cloud-ready")),
      "the no-new-claims rule names the padding the Dec 22 eval caught")
check([b["source"] for b in out["tailored_bullets"]] == [CHURN, TABLEAU], "the two bullets with their numbers are kept")
check(len(out["dropped_bullets"]) == 1 and out["dropped_bullets"][0]["source"] == PIPELINE
      and out["dropped_bullets"][0]["problem"] == "drops number(s) from the source: 6, 30",
      f"the bullet that lost 6 and 30 is recorded with its reason ({out['dropped_bullets']})")

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED")
raise SystemExit(1 if failures else 0)
