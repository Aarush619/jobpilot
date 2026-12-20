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

import os

# Tried in order. All are free. Groq's limits are per model, so each has its own
# daily quota. Model IDs are from Groq's "Supported Models" page (Dec 2026).
DEFAULT_JUDGES = [
    "groq:qwen/qwen3.8-27b",            # Alibaba. The calibrated judge (kappa numbers in README)
    "google_genai:gemini-flash-latest",  # Google. Only used if GOOGLE_API_KEY is set
    "groq:llama-3.3-70b-versatile",      # Meta
    "groq:minimaxai/minimax-m2.7",       # MiniMax (Groq "preview" model)
    "groq:meta-models/muse-spark-open",  # Meta (Groq "preview" model)
    "groq:llama-3.1-8b-instant",         # Meta, small: a weaker judge
    "groq:openai/gpt-oss-20b",           # SAME family as the agent: last resort only
]

AGENT_FAMILY = "openai/gpt-oss"  # the agent runs on groq:openai/gpt-oss-120b


def candidate_list():
    if os.getenv("JUDGE_MODELS"):
        return [m.strip() for m in os.environ["JUDGE_MODELS"].split(",") if m.strip()]
    if os.getenv("JUDGE_MODEL"):
        return [os.environ["JUDGE_MODEL"]]
    return list(DEFAULT_JUDGES)


def has_key(model: str) -> bool:
    """Skip a provider whose API key isn't set, instead of failing on it."""
    provider = model.split(":", 1)[0]
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY"))
    if provider == "google_genai":
        return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return True  # other providers: let the call itself say if a key is missing


def model_kwargs(model: str) -> dict:
    """Per-model settings. Groq's free tier caps OUTPUT tokens per minute and counts
    the max you *allow*, so keep max_tokens small, and switch thinking off where possible."""
    if not model.startswith("groq:"):
        return {}
    name = model.split(":", 1)[1]
    small = int(os.getenv("JUDGE_MAX_TOKENS", "250"))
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


def classify(err: Exception) -> str:
    """'dead'  = don't try this model again this run (daily quota, no access, retired)
    'skip'  = only skip it for this call (per-minute limit, overloaded server)
    'raise' = a real bug: stop, don't hide it"""
    status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
    text = f"{type(err).__name__} {err}".lower()
    if status == 429 or "rate limit" in text or "resource_exhausted" in text or "quota" in text:
        daily = any(s in text for s in ("per day", "(rpd)", "(tpd)", "daily", "quota"))
        return "dead" if daily else "skip"
    if status in (400, 401, 403, 404, 410) or any(s in text for s in (
            "model_not_found", "does not exist", "decommissioned", "not found",
            "do not have access", "permission", "invalid api key", "api_key")):
        return "dead"
    if (status and status >= 500) or any(s in text for s in (
            "over capacity", "unavailable", "timeout", "timed out", "connection")):
        return "skip"
    return "raise"


class FailoverJudge:
    """invoke(prompt) -> (text, model_used). Tries candidates in order."""

    def __init__(self, models, rate_limiter=None, make_model=None, log=print):
        self.models = [m for m in models if has_key(m)]
        skipped = [m for m in models if m not in self.models]
        self.rate_limiter = rate_limiter
        self._make = make_model or self._init_chat_model
        self._clients = {}
        self.dead = {}  # model -> reason, for the rest of this run
        self.log = log
        self._warned_same_family = False
        if skipped:
            log(f"[judge] skipped (no API key): {', '.join(skipped)}")
        if not self.models:
            raise RuntimeError("No judge model has an API key set (GROQ_API_KEY / GOOGLE_API_KEY).")

    @property
    def primary(self):
        return self.models[0]

    def _init_chat_model(self, model):
        from langchain.chat_models import init_chat_model

        return init_chat_model(model, temperature=0, rate_limiter=self.rate_limiter,
                               max_retries=4,  # back off and retry if a per-minute limit is hit
                               **model_kwargs(model))

    def _client(self, model):
        if model not in self._clients:
            self._clients[model] = self._make(model)
        return self._clients[model]

    def invoke(self, prompt):
        problems = []
        for model in self.models:
            if model in self.dead:
                continue
            try:
                client = self._client(model)
            except Exception as err:  # noqa: BLE001 - e.g. a setting this model doesn't take
                self.dead[model] = f"could not set up: {str(err).splitlines()[0][:120]}"
                problems.append(f"{model}: {self.dead[model]}")
                self.log(f"[judge] {model} is out for this run ({self.dead[model]}). Trying the next model.")
                continue
            try:
                reply = client.invoke(prompt)
            except Exception as err:  # noqa: BLE001 - classified below
                kind = classify(err)
                if kind == "raise":
                    raise
                reason = str(err).splitlines()[0][:160]
                problems.append(f"{model}: {reason}")
                if kind == "dead":
                    self.dead[model] = reason
                    self.log(f"[judge] {model} is out for this run ({reason}). Trying the next model.")
                else:
                    self.log(f"[judge] {model} busy for this call ({reason}). Trying the next model.")
                continue
            if AGENT_FAMILY in model and not self._warned_same_family:
                self._warned_same_family = True
                self.log(f"[judge] WARNING: using {model}, the same family as the agent. "
                         "Scores may be biased toward the agent.")
            text = reply.content
            return (text if isinstance(text, str) else str(text)), model
        raise JudgeUnavailable("; ".join(problems) or "every judge model is out for this run")


class JudgeUnavailable(RuntimeError):
    """Every candidate judge failed for this call."""
