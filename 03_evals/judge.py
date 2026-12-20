"""
The LLM judge, with automatic failover between free models.

Free tiers have DAILY limits per model (Groq: 100 requests a day for Qwen). When the
judge's model runs out, the eval used to crash halfway. Now the judge is an ordered
list of candidate models: if one is out of quota, unavailable on this account, or
retired, the judge moves on to the next one by itself, and remembers that the model
is out for the rest of the run (so it doesn't waste a request on it every call).

Order matters: candidates come from OTHER model families than the agent
(GPT-OSS, OpenAI) first, to avoid self-preference bias. The same-family model is
only a last resort, and the run prints a warning if it is used.

Pick your own list (comma-separated, tried in order):
    JUDGE_MODELS="groq:qwen/qwen3.8-27b,groq:llama-3.3-70b-versatile" python 03_evals/eval_weather.py
Or use exactly one judge, no failover:
    JUDGE_MODEL="groq:openai/gpt-oss-20b" python 03_evals/eval_weather.py
"""

import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "llm_failover", Path(__file__).resolve().parent.parent / "llm_failover.py")
llm_failover = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_failover)

# Tried in order. All are free. Groq's limits are per model, so each has its own
# daily quota. Model IDs are from Groq's "Supported Models" page (Dec 2026).
DEFAULT_JUDGES = [
    "groq:qwen/qwen3.8-27b",            # Alibaba. The calibrated judge (kappa numbers in README)
    "google_genai:gemini-flash-latest",  # Google. Only used if GOOGLE_API_KEY is set
    "mistralai:mistral-small-latest",    # Mistral. Only used if MISTRAL_API_KEY is set
    "groq:llama-3.3-70b-versatile",      # Meta
    "groq:minimaxai/minimax-m2.7",       # MiniMax (Groq "preview" model)
    "groq:meta-models/muse-spark-open",  # Meta (Groq "preview" model)
    "groq:llama-3.1-8b-instant",         # Meta, small: a weaker judge
    "groq:openai/gpt-oss-20b",           # SAME family as the agent: last resort only
]

AGENT_FAMILY = "openai/gpt-oss"  # the agent runs on groq:openai/gpt-oss-120b
JudgeUnavailable = llm_failover.AllModelsUnavailable
classify = llm_failover.classify


def candidate_list():
    return llm_failover.parse_list("JUDGE_MODELS", "JUDGE_MODEL", DEFAULT_JUDGES)


def model_kwargs(model: str) -> dict:
    """Per-model settings. Groq's free tier caps OUTPUT tokens per minute and counts
    the max you *allow*, so keep max_tokens small, and switch thinking off where possible."""
    small = int(os.getenv("JUDGE_MAX_TOKENS", "250"))
    if model.startswith("mistralai:"):
        return {"max_tokens": small}
    if not model.startswith("groq:"):
        return {}
    name = model.split(":", 1)[1]
    # Models that always "think" need room for the hidden reasoning before the answer.
    thinking = int(os.getenv("JUDGE_REASONING_MAX_TOKENS", "1000"))
    if "qwen" in name:
        return {"max_tokens": small, "reasoning_effort": "none"}  # thinking fully off
    if name.startswith("openai/gpt-oss"):
        return {"max_tokens": thinking, "reasoning_effort": "low"}  # reasoning can't be switched off
    if "muse-spark" in name:
        return {"max_tokens": thinking, "reasoning_effort": "low", "reasoning_format": "hidden"}
    if "minimax" in name:
        return {"max_tokens": thinking, "reasoning_format": "hidden"}
    return {"max_tokens": small}


def _init_chat_model(model, rate_limiter):
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, temperature=0, rate_limiter=rate_limiter,
                           max_retries=4,  # back off and retry if a per-minute limit is hit
                           **model_kwargs(model))


class FailoverJudge:
    """invoke(prompt) -> (text, model_used). Tries candidates in order (see llm_failover.py)."""

    def __init__(self, models, rate_limiter=None, make_model=None, log=print):
        self._fm = llm_failover.FailoverModel(
            models, make_model or _init_chat_model, name="judge", rate_limiter=rate_limiter,
            warn_family=AGENT_FAMILY, log=log)
        self.models, self.dead = self._fm.models, self._fm.dead

    @property
    def primary(self):
        return self._fm.primary

    def invoke(self, prompt):
        text = self._fm.invoke(prompt).content
        return (text if isinstance(text, str) else str(text)), self._fm.last_used
