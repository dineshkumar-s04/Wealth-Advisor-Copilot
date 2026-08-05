"""Tests for the provider abstraction in `backend.llm`.

No network access and no API key required. The point is to verify the
*wiring* -- that provider selection, model overrides and credential errors
behave correctly -- not that a remote model returns good text.

`backend.llm` reads configuration at import time, so each test reloads the
module with a patched environment.
"""

import importlib
import sys

import pytest


def load_llm(monkeypatch, **env):
    """Reload backend.llm with a clean, explicitly-set environment."""
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_MODEL",
        "ANTHROPIC_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    for key, value in env.items():
        monkeypatch.setenv(key, value)

    # Stop python-dotenv from reintroducing the developer's real .env.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)

    sys.modules.pop("backend.llm", None)
    return importlib.import_module("backend.llm")


# =====================================================================
# Provider selection
# =====================================================================

def test_defaults_to_gemini(monkeypatch):
    llm = load_llm(monkeypatch)
    assert llm.PROVIDER == "gemini"
    assert llm.MODEL_NAME == "gemini-flash-latest"


def test_anthropic_provider_selects_claude_model(monkeypatch):
    llm = load_llm(monkeypatch, LLM_PROVIDER="anthropic")
    assert llm.PROVIDER == "anthropic"
    assert llm.MODEL_NAME.startswith("claude")


def test_provider_is_case_and_whitespace_insensitive(monkeypatch):
    llm = load_llm(monkeypatch, LLM_PROVIDER="  Anthropic  ")
    assert llm.PROVIDER == "anthropic"


def test_model_can_be_overridden(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_MODEL="gemini-2.5-pro")
    assert llm.MODEL_NAME == "gemini-2.5-pro"


def test_unknown_provider_fails_loudly_at_import(monkeypatch):
    """A typo in .env should be an immediate, readable error."""
    with pytest.raises(Exception) as exc:
        load_llm(monkeypatch, LLM_PROVIDER="openai")
    assert "openai" in str(exc.value)


# =====================================================================
# Credentials
# =====================================================================

def test_missing_key_raises_a_useful_message(monkeypatch):
    llm = load_llm(monkeypatch)
    with pytest.raises(llm.LLMConfigError) as exc:
        llm._get_client()

    message = str(exc.value)
    assert "GEMINI_API_KEY" in message
    assert ".env" in message


def test_anthropic_missing_key_names_the_right_variable(monkeypatch):
    llm = load_llm(monkeypatch, LLM_PROVIDER="anthropic")
    with pytest.raises(llm.LLMConfigError) as exc:
        llm._get_client()
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_import_succeeds_without_any_key(monkeypatch):
    """Import must not require credentials.

    Client construction is lazy precisely so that a missing key does not take
    the whole API down at startup, and so the test suite does not need one.
    """
    llm = load_llm(monkeypatch)
    assert llm.MODEL_NAME
    assert llm.describe()["api_key_configured"] is False


def test_describe_never_leaks_the_key(monkeypatch):
    secret = "super-secret-key-value"
    llm = load_llm(monkeypatch, GEMINI_API_KEY=secret)

    info = llm.describe()
    assert info["api_key_configured"] is True
    assert secret not in str(info)


# =====================================================================
# Dispatch
# =====================================================================

def test_gemini_path_strips_whitespace(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")

    class FakeResponse:
        text = "  advice with padding  "

    class FakeModels:
        def generate_content(self, model, contents):
            assert model == llm.MODEL_NAME
            assert contents == "prompt text"
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(llm, "_get_client", lambda: FakeClient())
    assert llm.generate("prompt text") == "advice with padding"


def test_gemini_none_response_becomes_empty_string(monkeypatch):
    """A blocked or empty completion returns None; it must not crash."""
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")

    class FakeResponse:
        text = None

    class FakeModels:
        def generate_content(self, model, contents):
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(llm, "_get_client", lambda: FakeClient())
    assert llm.generate("prompt") == ""


def test_anthropic_path_concatenates_text_blocks(monkeypatch):
    llm = load_llm(monkeypatch, LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="x")

    class Block:
        def __init__(self, type_, text=""):
            self.type = type_
            self.text = text

    class FakeResponse:
        content = [
            Block("text", "first part"),
            Block("thinking", "ignored"),
            Block("text", "second part"),
        ]

    class FakeMessages:
        def create(self, model, max_tokens, messages):
            assert messages[0]["content"] == "prompt"
            assert max_tokens == llm.MAX_OUTPUT_TOKENS
            return FakeResponse()

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(llm, "_get_client", lambda: FakeClient())
    assert llm.generate("prompt") == "first part\nsecond part"


def test_client_is_cached_across_calls(monkeypatch):
    """Build the client once, not once per request."""
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")

    builds = []

    class FakeGenaiModule:
        @staticmethod
        def Client(api_key, **kwargs):
            builds.append(api_key)
            # The real client now receives a timeout in milliseconds.
            assert kwargs["http_options"]["timeout"] == (
                llm.REQUEST_TIMEOUT_SECONDS * 1000
            )
            return object()

    monkeypatch.setitem(
        sys.modules, "google", type("google", (), {"genai": FakeGenaiModule})
    )
    monkeypatch.setitem(sys.modules, "google.genai", FakeGenaiModule)

    first = llm._get_client()
    second = llm._get_client()

    assert first is second
    assert builds == ["x"]


# =====================================================================
# Generators use the shared layer
# =====================================================================

def test_all_generators_route_through_generate(monkeypatch):
    """No generator may hold its own client or call an SDK directly."""
    import backend.compliance_checker as compliance
    import backend.explanation_generator as explanation
    import backend.recommendation as recommendation
    import backend.report_generator as report
    import backend.revision_generator as revision

    modules = [recommendation, explanation, compliance, report, revision]

    for module in modules:
        assert hasattr(module, "generate"), f"{module.__name__} lost its import"
        assert not hasattr(module, "client"), (
            f"{module.__name__} still builds its own client"
        )

    client_data = {
        "name": "Test Client",
        "risk_profile": "Moderate",
        "portfolio_value": 100000,
        "investment_goal": "Retirement",
    }

    captured = []

    def fake_generate(prompt):
        captured.append(prompt)
        return "stub reply"

    for module in modules:
        monkeypatch.setattr(module, "generate", fake_generate)

    assert recommendation.generate_recommendation(client_data) == "stub reply"
    assert explanation.generate_explanation(client_data, "rec") == "stub reply"
    assert compliance.check_compliance(client_data, "rec") == "stub reply"
    assert report.generate_report(client_data, "rec") == "stub reply"
    assert revision.revise_recommendation(client_data, "rec", "fb") == "stub reply"

    assert len(captured) == 5
    # Every prompt must actually carry the client profile.
    for prompt in captured:
        assert "Test Client" in prompt


# =====================================================================
# Retry behaviour (Task 3)
# =====================================================================

class FakeAPIError(Exception):
    """Mimics google-genai's APIError, which carries `.code`."""

    def __init__(self, code: int):
        self.code = code
        super().__init__(f"{code} error")


def install_flaky_gemini(monkeypatch, llm, failures, error=None):
    """Stub the Gemini path to fail `failures` times, then succeed."""
    state = {"calls": 0}
    error = error or FakeAPIError(429)

    def fake_call(prompt):
        state["calls"] += 1
        if state["calls"] <= failures:
            raise error
        return "eventual success"

    monkeypatch.setattr(llm, "_generate_gemini", fake_call)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)  # no real waiting
    return state


def test_transient_failure_is_retried_and_succeeds(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    state = install_flaky_gemini(monkeypatch, llm, failures=1)

    result = llm.generate("prompt")

    # Check `.attempts` before the equality assertion: comparing to a literal
    # narrows the type to that literal, which no longer carries the attribute.
    assert result.attempts == 2  # surfaced so the UI can report it
    assert state["calls"] == 2
    assert result == "eventual success"


def test_first_attempt_success_reports_one_attempt(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    install_flaky_gemini(monkeypatch, llm, failures=0)

    result = llm.generate("prompt")

    assert result.attempts == 1
    assert isinstance(result, str)  # still a plain string to every caller


def test_exhausted_retries_raise_unavailable(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    state = install_flaky_gemini(monkeypatch, llm, failures=99)

    with pytest.raises(llm.LLMUnavailableError) as exc:
        llm.generate("prompt")

    assert state["calls"] == llm.MAX_ATTEMPTS
    assert "try again" in str(exc.value).lower()


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_errors_are_not_retried(monkeypatch, status):
    """A 400 fails identically on retry; retrying only delays the message."""
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    state = install_flaky_gemini(
        monkeypatch, llm, failures=99, error=FakeAPIError(status)
    )

    with pytest.raises(llm.LLMUnavailableError) as exc:
        llm.generate("prompt")

    assert state["calls"] == 1, "permanent error must not be retried"
    assert "will not" in str(exc.value).lower()


@pytest.mark.parametrize("status", [429, 503])
def test_retryable_statuses(monkeypatch, status):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    state = install_flaky_gemini(
        monkeypatch, llm, failures=1, error=FakeAPIError(status)
    )

    assert llm.generate("prompt") == "eventual success"
    assert state["calls"] == 2


def test_connection_errors_without_status_are_retried(monkeypatch):
    """A socket-level failure has no HTTP status but is the transient case."""
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")

    class ConnectionResetError_(Exception):
        pass

    ConnectionResetError_.__name__ = "APIConnectionError"

    state = install_flaky_gemini(
        monkeypatch, llm, failures=1, error=ConnectionResetError_("reset")
    )

    assert llm.generate("prompt") == "eventual success"
    assert state["calls"] == 2


def test_backoff_grows_exponentially(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    monkeypatch.setattr(llm, "MAX_ATTEMPTS", 4)
    monkeypatch.setattr(llm, "RETRY_BACKOFF_SECONDS", 1.0)

    delays = []
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    monkeypatch.setattr(
        llm, "_generate_gemini", lambda p: (_ for _ in ()).throw(FakeAPIError(429))
    )

    with pytest.raises(llm.LLMUnavailableError):
        llm.generate("prompt")

    assert delays == [1.0, 2.0, 4.0]


def test_config_errors_are_not_swallowed_as_transient(monkeypatch):
    """LLMConfigError must propagate unchanged, not become a 503."""
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")

    def raise_config(prompt):
        raise llm.LLMConfigError("bad model name")

    monkeypatch.setattr(llm, "_generate_gemini", raise_config)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    with pytest.raises(llm.LLMConfigError):
        llm.generate("prompt")


def test_timeout_defaults_are_sane(monkeypatch):
    llm = load_llm(monkeypatch, GEMINI_API_KEY="x")
    assert 0 < llm.REQUEST_TIMEOUT_SECONDS <= 300
    assert llm.MAX_ATTEMPTS >= 1
    assert llm.RETRYABLE_STATUS_CODES == {429, 503}