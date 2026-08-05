"""Single point of contact with the language model.

Why this module exists
----------------------
Previously each of the six generator modules built its own client at import
time. That caused three concrete problems:

1. `explanation_generator.py` and `compliance_checker.py` read
   `GOOGLE_API_KEY` while `.env` defined `GEMINI_API_KEY`. They worked only
   because the SDK silently falls back to reading the environment itself --
   a bug that happened to be invisible.
2. Four modules called bare `load_dotenv()`, which resolves relative to the
   *working directory*. Start uvicorn from anywhere but the project root and
   they stopped finding the key, while the one module using an absolute path
   kept working. A confusing, environment-dependent failure.
3. Swapping provider or model meant editing six files.

Everything now goes through `generate(prompt)`. The generators know nothing
about which provider is behind it.

Configuration (.env)
--------------------
    LLM_PROVIDER=gemini          # gemini | anthropic
    GEMINI_API_KEY=...           # required when provider=gemini
    ANTHROPIC_API_KEY=...        # required when provider=anthropic
    GEMINI_MODEL=...             # optional override
    ANTHROPIC_MODEL=...          # optional override

Note on model names: provider model strings change over time. If a call fails
with an unknown-model error, check the provider's current model list
(https://ai.google.dev/gemini-api/docs/models or
https://docs.claude.com/en/docs/about-claude/models) and set the override.
"""

import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Absolute path, so the key is found regardless of the working directory the
# server was started from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GEMINI = "gemini"
ANTHROPIC = "anthropic"

PROVIDER = os.getenv("LLM_PROVIDER", GEMINI).strip().lower()

DEFAULT_MODELS = {
    GEMINI: "gemini-flash-latest",
    ANTHROPIC: "claude-sonnet-5",
}

_MODEL_ENV_VAR = {
    GEMINI: "GEMINI_MODEL",
    ANTHROPIC: "ANTHROPIC_MODEL",
}

_KEY_ENV_VAR = {
    GEMINI: "GEMINI_API_KEY",
    ANTHROPIC: "ANTHROPIC_API_KEY",
}

# How many tokens the model may produce. Reports are the longest artefact.
MAX_OUTPUT_TOKENS = 2048

# ---- Reliability settings ------------------------------------------
# Per-attempt wall clock limit. Without this a hung connection blocks the
# endpoint until the *client* gives up, which surfaces as a confusing
# frontend timeout for what is really a server-side stall.
REQUEST_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# Total attempts, including the first. 2 means one initial call plus one
# retry: enough to absorb a single transient blip without making the advisor
# stare at a spinner for three multiples of the latency.
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "2"))

# Base for exponential backoff: attempt N waits BASE * 2**(N-1) seconds.
RETRY_BACKOFF_SECONDS = float(os.getenv("LLM_RETRY_BACKOFF", "1.0"))

# Only these HTTP statuses are retried. A 400 or 401 fails identically on a
# second attempt, so retrying it just doubles the time to the error message.
# Widen this set here if you want 500/502/504 covered too.
RETRYABLE_STATUS_CODES = {429, 503}


class LLMError(RuntimeError):
    """Base class for every failure originating in this module."""


class LLMConfigError(LLMError):
    """Provider or credentials are misconfigured.

    A deployment problem, not a transient one: retrying will not help, and
    the API surfaces it as a 500.
    """


class LLMUnavailableError(LLMError):
    """The provider could not be reached, or refused the request transiently.

    Rate limits, upstream 503s, connection resets and timeouts. The API
    surfaces these as 503 so the advisor knows to simply try again.
    """


class GeneratedText(str):
    """A model reply that also records how many attempts it took.

    A `str` subclass so every existing caller -- prompt builders, SQLAlchemy
    columns, JSON serialisation -- keeps working untouched, while the endpoint
    layer can still read `.attempts` to tell the UI a retry happened.
    """

    attempts: int

    def __new__(cls, text: str, attempts: int = 1) -> "GeneratedText":
        obj = super().__new__(cls, text)
        obj.attempts = attempts
        return obj


def _resolve_model() -> str:
    if PROVIDER not in DEFAULT_MODELS:
        supported = ", ".join(sorted(DEFAULT_MODELS))
        raise LLMConfigError(
            f"Unknown LLM_PROVIDER {PROVIDER!r}. Supported: {supported}."
        )
    return os.getenv(_MODEL_ENV_VAR[PROVIDER]) or DEFAULT_MODELS[PROVIDER]


# Recorded on every recommendation row, so the audit trail says which model
# produced the advice.
MODEL_NAME = _resolve_model()

# Clients are built lazily and cached. Building at import time meant a missing
# key crashed the whole app on startup -- and made the test suite require a
# key it never actually used.
_client = None


def _api_key() -> str:
    var = _KEY_ENV_VAR[PROVIDER]
    key = os.getenv(var)
    if not key:
        raise LLMConfigError(
            f"{var} is not set. Copy .env.example to .env and add your key."
        )
    return key


def _get_client() -> Any:
    """Return the cached provider client, building it on first use.

    Annotated `Any` because the concrete type depends on LLM_PROVIDER, and the
    non-selected provider's package may not even be installed.
    """
    global _client

    if _client is not None:
        return _client

    # Validate credentials BEFORE importing the SDK. Otherwise a user who has
    # set LLM_PROVIDER=anthropic but not installed the package sees a bare
    # ModuleNotFoundError, which says nothing about the actual problem.
    key = _api_key()

    if PROVIDER == GEMINI:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise LLMConfigError(
                "The google-genai package is not installed. "
                "Run: pip install google-genai"
            ) from exc

        # google-genai takes the timeout in MILLISECONDS.
        _client = genai.Client(
            api_key=key,
            http_options={"timeout": REQUEST_TIMEOUT_SECONDS * 1000},
        )

    elif PROVIDER == ANTHROPIC:
        try:
            import anthropic
        except ImportError as exc:
            raise LLMConfigError(
                "The anthropic package is not installed. "
                "Run: pip install anthropic"
            ) from exc

        # max_retries=0 so this module is the only retry layer; otherwise the
        # SDK silently retries underneath us and the backoff compounds.
        _client = anthropic.Anthropic(
            api_key=key,
            timeout=float(REQUEST_TIMEOUT_SECONDS),
            max_retries=0,
        )

    else:  # pragma: no cover - guarded by _resolve_model at import
        raise LLMConfigError(f"Unknown LLM_PROVIDER {PROVIDER!r}")

    return _client


def _generate_gemini(prompt: str) -> str:
    response = _get_client().models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return (response.text or "").strip()


def _generate_anthropic(prompt: str) -> str:
    response = _get_client().messages.create(
        model=MODEL_NAME,
        max_tokens=MAX_OUTPUT_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    # `content` is a list of blocks; concatenate the text ones.
    parts = [
        block.text
        for block in response.content
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(parts).strip()


def _status_code(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction across both SDKs.

    google-genai puts it on `.code`; the Anthropic SDK uses `.status_code`.
    Anything else (a connection reset, a DNS failure) has no status at all.
    """
    for attribute in ("code", "status_code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value

    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _is_transient(exc: Exception) -> bool:
    """Whether `exc` is worth a second attempt."""
    status = _status_code(exc)

    if status is not None:
        return status in RETRYABLE_STATUS_CODES

    # No status code means the request never got a reply -- a socket timeout,
    # reset connection or DNS blip. Those are exactly the transient case.
    name = type(exc).__name__.lower()
    return any(word in name for word in ("timeout", "connection", "network"))


def generate(prompt: str) -> GeneratedText:
    """Send `prompt` to the configured provider and return the text reply.

    Retries transient failures up to MAX_ATTEMPTS with exponential backoff.
    Raises LLMUnavailableError once attempts are exhausted, and LLMConfigError
    for anything that retrying cannot fix.
    """
    if PROVIDER == GEMINI:
        call = _generate_gemini
    elif PROVIDER == ANTHROPIC:
        call = _generate_anthropic
    else:  # pragma: no cover - guarded at import
        raise LLMConfigError(f"Unknown LLM_PROVIDER {PROVIDER!r}")

    last_exc: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return GeneratedText(call(prompt), attempts=attempt)

        except LLMError:
            # Config errors and the like: already typed, never retryable.
            raise

        except Exception as exc:  # noqa: BLE001 - SDK exception types vary
            last_exc = exc
            status = _status_code(exc)

            if not _is_transient(exc):
                logger.error(
                    "LLM call failed permanently (status=%s): %s", status, exc
                )
                raise LLMUnavailableError(
                    f"The model provider rejected the request "
                    f"({status or type(exc).__name__}). This will not "
                    f"succeed on retry -- check the model name and API key."
                ) from exc

            if attempt < MAX_ATTEMPTS:
                delay = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "LLM call failed transiently (status=%s, attempt %s/%s); "
                    "retrying in %.1fs",
                    status, attempt, MAX_ATTEMPTS, delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "LLM call failed after %s attempts (status=%s): %s",
                    MAX_ATTEMPTS, status, exc,
                )

    raise LLMUnavailableError(
        f"The model provider was unavailable after {MAX_ATTEMPTS} attempts "
        f"({_status_code(last_exc) if last_exc else 'no response'}). "
        f"Please try again in a moment."
    ) from last_exc


def describe() -> dict:
    """Non-secret config summary, useful for a health endpoint or debugging."""
    return {
        "provider": PROVIDER,
        "model": MODEL_NAME,
        "api_key_configured": bool(os.getenv(_KEY_ENV_VAR.get(PROVIDER, ""))),
    }