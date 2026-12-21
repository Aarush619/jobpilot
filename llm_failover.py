"""
Failover between free LLMs, shared by the agent (step 01) and the eval judge (step 03).

Free tiers have DAILY limits per model (Groq: 100 requests a day). A FailoverModel holds
an ordered list of candidate models. If one is out of daily quota, not available on your
account, or retired, it moves on to the next one by itself, and remembers that the model
is out for the rest of the run (so it doesn't waste a request on it every call).

Folders here start with a digit, so scripts load this file by path:
    spec = importlib.util.spec_from_file_location("llm_failover", ROOT / "llm_failover.py")
"""

import os

# The agents' default list (step 01 weather agent and step 04 JobPilot).
# Qwen is left out on purpose: it's the evals' judge, and it breaks tool-call output.
DEFAULT_AGENT_MODELS = [
    "groq:openai/gpt-oss-120b",          # first choice
    "groq:openai/gpt-oss-20b",           # same family, smaller, its own daily quota
    "mistralai:mistral-small-latest",    # only if MISTRAL_API_KEY is set (before Gemini, which the judge prefers)
    "google_genai:gemini-flash-latest",  # only if GOOGLE_API_KEY is set
    "groq:meta-models/muse-spark-open",  # only once its terms are accepted in the Groq console
]


def agent_kwargs(model: str) -> dict:
    """Extra settings an agent model needs."""
    return {"reasoning_effort": "low"} if "muse-spark" in model else {}  # it always thinks


def text_of(content) -> str:
    """A reply's text. Some models (e.g. Gemini) return a list of parts, not a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "")
                       for p in content if isinstance(p, (str, dict)))
    return str(content)


def parse_list(env_list: str, env_single: str, default):
    """LIST env var (comma-separated, tried in order) > SINGLE env var (no failover) > default."""
    if os.getenv(env_list):
        return [m.strip() for m in os.environ[env_list].split(",") if m.strip()]
    if os.getenv(env_single):
        return [os.environ[env_single]]
    return list(default)


def has_key(model: str) -> bool:
    """Skip a provider whose API key isn't set, instead of failing on it."""
    provider = model.split(":", 1)[0]
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY"))
    if provider == "google_genai":
        return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if provider == "mistralai":
        return bool(os.getenv("MISTRAL_API_KEY"))
    return True  # other providers: let the call itself say if a key is missing


def classify(err: Exception) -> str:
    """'dead'  = don't try this model again this run (daily quota, no access, retired)
    'skip'  = only skip it for this call (per-minute limit, overloaded server)
    'raise' = a real bug: stop, don't hide it"""
    status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
    text = f"{type(err).__name__} {err}".lower()
    if status == 429 or "rate limit" in text or "resource_exhausted" in text or "quota" in text:
        daily = any(s in text for s in ("per day", "(rpd)", "(tpd)", "daily", "quota"))
        return "dead" if daily else "skip"
    # A one-off bad reply (the model skipped the required tool call, or wrote broken JSON)
    # says nothing about tomorrow's calls: skip the model for this call only.
    if any(s in text for s in ("tool_use_failed", "json_validate_failed", "output_parse_failed")):
        return "skip"
    # Any other 4xx (no access, retired model, bad key, 402 "needs a subscription" from
    # Mistral...) means this model won't work today: move on rather than crash the run.
    if (status and 400 <= status < 500) or any(s in text for s in (
            "model_not_found", "does not exist", "decommissioned", "not found",
            "do not have access", "permission", "invalid api key", "api_key",
            "subscription", "billing")):
        return "dead"
    if (status and status >= 500) or any(s in text for s in (
            "over capacity", "unavailable", "timeout", "timed out", "connection")):
        return "skip"
    return "raise"


class AllModelsUnavailable(RuntimeError):
    """Every candidate model failed for this call."""


class FailoverModel:
    """invoke(input) -> the first candidate's reply that works.

    make_model(model_name, rate_limiter) builds one candidate (lazily, on first use).
    After each call, last_used says which model answered, and used lists them all.
    Set .rate_limiter before the first call to share one limiter across candidates.
    """

    def __init__(self, models, make_model, name="model", rate_limiter=None,
                 warn_family=None, log=print):
        self.name = name
        self.models = [m for m in models if has_key(m)]
        skipped = [m for m in models if m not in self.models]
        self.rate_limiter = rate_limiter
        self._make = make_model
        self._clients = {}
        self.dead = {}  # model -> reason, for the rest of this run
        self.last_used = None
        self.used = []
        self.log = log
        self.warn_family = warn_family  # e.g. warn if the judge ends up in the agent's family
        self._warned = False
        if skipped:
            log(f"[{name}] skipped (no API key): {', '.join(skipped)}")
        if not self.models:
            raise RuntimeError(f"No {name} model has an API key set (GROQ_API_KEY / GOOGLE_API_KEY / MISTRAL_API_KEY).")

    @property
    def primary(self):
        return self.models[0]

    def _out(self, model, reason, problems):
        self.dead[model] = reason
        problems.append(f"{model}: {reason}")
        self.log(f"[{self.name}] {model} is out for this run ({reason}). Trying the next model.")

    def with_structured_output(self, schema, **kwargs):
        """Like a chat model's with_structured_output, with failover kept."""
        key = ("structured", schema, repr(sorted(kwargs.items())))
        return _View(self, key, lambda base: base.with_structured_output(schema, **kwargs))

    def _client(self, model, key=None, build=None):
        if (model, None) not in self._clients:
            self._clients[(model, None)] = self._make(model, self.rate_limiter)
        if key is None:
            return self._clients[(model, None)]
        if (model, key) not in self._clients:
            self._clients[(model, key)] = build(self._clients[(model, None)])
        return self._clients[(model, key)]

    def invoke(self, value, *args, **kwargs):
        return self._invoke(None, None, value, *args, **kwargs)

    def _invoke(self, key, build, value, *args, **kwargs):
        problems = []
        for model in self.models:
            if model in self.dead:
                continue
            try:
                client = self._client(model, key, build)
            except Exception as err:  # noqa: BLE001 - e.g. a setting this model doesn't take
                self._out(model, f"could not set up: {str(err).splitlines()[0][:120]}", problems)
                continue
            try:
                reply = client.invoke(value, *args, **kwargs)
            except Exception as err:  # noqa: BLE001 - classified below
                kind = classify(err)
                if kind == "raise":
                    raise
                reason = str(err).splitlines()[0][:160]
                if kind == "dead":
                    self._out(model, reason, problems)
                else:
                    problems.append(f"{model}: {reason}")
                    self.log(f"[{self.name}] {model} busy for this call ({reason}). Trying the next model.")
                continue
            if self.warn_family and self.warn_family in model and not self._warned:
                self._warned = True
                self.log(f"[{self.name}] WARNING: using {model}, the same family as the agent. "
                         "Scores may be biased toward the agent.")
            self.last_used = model
            self.used.append(model)
            return reply
        raise AllModelsUnavailable("; ".join(problems) or f"every {self.name} model is out for this run")


class _View:
    """model.with_structured_output(Form): same candidates, same dead list, new output shape."""

    def __init__(self, parent, key, build):
        self._parent, self._key, self._build = parent, key, build

    def invoke(self, value, *args, **kwargs):
        return self._parent._invoke(self._key, self._build, value, *args, **kwargs)
