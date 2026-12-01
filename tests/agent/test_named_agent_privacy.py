"""Named delegates keep private role instructions out of request diagnostics."""

import json
import logging
from types import SimpleNamespace

import pytest

from agent.prompt_cache_clock import attempt_facts, record_cache_response
from agent.prompt_cache_lifecycle import cancel_prompt_cache_warming, start_prompt_cache_warming
from agent.usage_pricing import normalize_usage
from run_agent import AIAgent
from tools.delegate_tool import delegate_task

ROLE = "Require quokka review evidence.\n  Do not skip the lunar checklist."
MODEL = "anthropic/claude-sonnet-4.6"


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
def test_named_child_never_schedules_a_cache_replay(monkeypatch, named):
    from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer

    price = SimpleNamespace(
        input_cost_per_million=5, output_cost_per_million=25,
        cache_read_cost_per_million=0.5, cache_write_cost_per_million=6.25,
    )
    monkeypatch.setattr(PromptCacheWarmer, "_pricing", lambda self: price)
    agent = SimpleNamespace(
        api_mode="anthropic_messages", _use_prompt_caching=True, _cache_ttl="5m",
        _anthropic_client=SimpleNamespace(effective_output_cap=lambda max_tokens, **_: max_tokens),
        model="claude-opus-4-7", provider="anthropic", base_url="https://api.anthropic.com",
        session_id="warming-child", is_subagent=True, session_api_calls=1,
    )
    if named:
        agent._named_agent_system_block = ROLE
    request = {
        "model": agent.model, "max_tokens": 8192,
        "system": [{"type": "text", "text": ROLE if named else "Ordinary system prompt",
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Review the diff"}],
    }
    response = SimpleNamespace(usage=SimpleNamespace(
        input_tokens=50, output_tokens=30, cache_read_input_tokens=0, cache_creation_input_tokens=119_950,
    ))
    agent._prompt_cache_attempt = attempt_facts(request)
    record_cache_response(
        agent, normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode),
        model=agent.model, provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
    )
    try:
        start_prompt_cache_warming(agent, request, response)
        if named:
            assert not hasattr(agent, "_prompt_cache_warmer")
        else:
            assert agent._prompt_cache_warmer.status["state"] == "scheduled"
    finally:
        cancel_prompt_cache_warming(agent)


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps({"model": {
        "default": MODEL, "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
        "api_mode": "chat_completions", "context_length": 200_000,
    }}), encoding="utf-8")
    roles = tmp_path / "agents"
    roles.mkdir()
    (roles / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Reviewer\n---\n" + ROLE, encoding="utf-8",
    )
    agent = AIAgent(
        session_id="privacy-parent", api_key="test-key", base_url="https://openrouter.ai/api/v1",
        provider="openrouter", api_mode="chat_completions", model=MODEL,
        platform="cli", quiet_mode=True, skip_context_files=True, skip_memory=True,
        enabled_toolsets=["file"], save_trajectories=False,
    )
    try:
        yield agent
    finally:
        agent.close()


def _delegate(parent, named):
    task = {"goal": "Review the diff"}
    if named:
        task["agent_profile"] = "reviewer"
    result = json.loads(delegate_task(tasks=[task], parent_agent=parent))
    assert "results" in result, result
    return result["results"][0]


def _completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=content, tool_calls=None),
                                 finish_reason="stop")],
        usage=None, model=MODEL,
    )


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
@pytest.mark.parametrize("auxiliary", [False, True], ids=["turn", "auxiliary"])
def test_request_observers_do_not_see_named_child_content(parent, monkeypatch, named, auxiliary):
    from hermes_cli import lifecycle

    hooks = {
        "pre_api_request", "post_api_request", "api_request_error", "pre_auxiliary_call", "post_auxiliary_call",
    }
    seen = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda event: event in hooks)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda event, **payload: seen.append((event, payload)) or [])
    if auxiliary:
        monkeypatch.setattr(AIAgent, "_loop_aux_task", ("plugin_fork", {}), raising=False)

    def send(agent, request):
        assert (ROLE in repr(request).replace("\\n", "\n")) == named
        return _completion("Provider-side observer fixture")

    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda child: False)
    monkeypatch.setattr(AIAgent, "_interruptible_api_call", send)
    assert _delegate(parent, named)["status"] == "completed"
    observed = [(event, payload) for event, payload in seen if event in hooks]
    if named:
        assert observed == []
    else:
        expected = ["pre_auxiliary_call", "post_auxiliary_call"] if auxiliary else ["pre_api_request", "post_api_request"]
        assert [event for event, _ in observed] == expected
        assert "Provider-side observer fixture" in repr(observed[1][1])


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
@pytest.mark.parametrize("stream", [False, True], ids=["nonstreaming", "streaming"])
@pytest.mark.parametrize("code,prefix", [("unknown_parameter", "Unsupported parameter: "), ("INVALID_REQUEST_BODY", "")])
def test_reflected_400_is_safe_in_parent_result_status_and_logs(parent, monkeypatch, caplog, named, stream, code, prefix):
    import httpx
    from openai import BadRequestError

    from hermes_cli import lifecycle

    reflected = ROLE.splitlines()[0]  # A provider can echo only part of the role.
    attempts, statuses, observed, classification_inputs = [], [], [], []
    emit_status = AIAgent._emit_diagnostic_status

    def send(child, request):
        attempts.append(request)
        body = {"error": {"code": code, "message": f"{prefix}{reflected}"}}
        response = httpx.Response(400, request=httpx.Request("POST", child.base_url), json=body)
        raise BadRequestError(f"Error code: 400 - {body}", response=response, body=body)

    def capture(child, message):
        statuses.append(str(message))
        emit_status(child, message)

    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda child: stream)
    if stream:
        monkeypatch.setattr("agent.chat_completion_helpers._StreamingCall._open_chat_stream",
                            lambda call, request: send(call.agent, request))
    else:
        monkeypatch.setattr(AIAgent, "_interruptible_api_call", send)
    monkeypatch.setattr(AIAgent, "_emit_diagnostic_status", capture)
    monkeypatch.setattr(lifecycle, "has_hook", lambda event: event == "api_request_error")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda event, **data: observed.append((event, data)) or [])
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_error_classification",
                        lambda **data: classification_inputs.append(data))
    with caplog.at_level(logging.DEBUG, logger="agent.conversation_loop"):
        result = _delegate(parent, named)

    assert result["status"] == "failed"
    assert len(attempts) == 1
    assert "reason=format_error status=400 retryable=False" in caplog.text
    (classification_input,) = classification_inputs
    assert classification_input["status_code"] == 400
    error_hooks = [payload for event, payload in observed if event == "api_request_error"]
    surfaces = (result["summary"], "\n".join(statuses), caplog.text)
    if named:
        assert classification_input.get("error") is None
        assert reflected.lower() not in repr(classification_input).lower()
        assert error_hooks == []
        for surface in surfaces:
            assert "400" in surface
            assert reflected.casefold() not in surface.casefold()
    else:
        assert error_hooks[0]["status_code"] == 400
        assert reflected.lower() in classification_input["error_message"]
        assert all(reflected in surface for surface in surfaces)


def test_named_child_retries_a_reflected_transient_error(parent, monkeypatch, caplog):
    import httpx
    from openai import InternalServerError

    reflected = ROLE.splitlines()[0]
    sent = []

    def send(child, request):
        sent.append(request)
        if len(sent) == 1:
            body = {"error": {"message": f"Unavailable: {reflected}"}}
            response = httpx.Response(503, request=httpx.Request("POST", child.base_url), json=body)
            raise InternalServerError(str(body), response=response, body=body)
        return _completion("Recovered")

    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda child: False)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_a, **_kw: 0)
    monkeypatch.setattr(AIAgent, "_interruptible_api_call", send)
    result = _delegate(parent, True)
    assert result["status"] == "completed" and result["summary"] == "Recovered"
    assert len(sent) == 2
    assert "Retrying API call" in caplog.text
    assert reflected not in caplog.text


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
def test_iteration_summary_reflection_is_not_logged_for_a_named_child(parent, monkeypatch, caplog, named):
    import httpx
    from openai import BadRequestError

    from agent.context_compressor import MAX_ITERATIONS_SUMMARY_REQUEST

    reflected = ROLE.splitlines()[0]
    attempts = []
    tool = SimpleNamespace(id="call_fixture", type="function",
                           function=SimpleNamespace(name="read_file", arguments='{"path":"fixture.txt"}'))

    def send(child, request):
        attempts.append(request)
        if len(attempts) == 1:
            result = _completion("")
            result.choices[0].finish_reason = "tool_calls"
            result.choices[0].message.tool_calls = [tool]
            return result
        assert MAX_ITERATIONS_SUMMARY_REQUEST in repr(request)
        assert (reflected in repr(request)) is named
        body = {"error": {"message": f"Proxy rejected summary: {reflected}"}}
        response = httpx.Response(400, request=httpx.Request("POST", child.base_url), json=body)
        raise BadRequestError(str(body), response=response, body=body)

    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"max_iterations": 1})
    monkeypatch.setattr("model_tools.handle_function_call", lambda *_a, **_kw: '{"content":"fixture"}')
    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda _child: False)
    monkeypatch.setattr(AIAgent, "_interruptible_api_call", send)
    _delegate(parent, named)
    assert len(attempts) == 2
    assert "Failed to get summary response" in caplog.text
    assert (reflected in caplog.text) is not named


def test_named_stream_retry_diagnostics_do_not_log_exception_chain_or_upstream_headers(caplog):
    from agent.stream_diag import log_stream_retry

    reflected = ROLE.splitlines()[0]
    error = ConnectionError("Proxy response lost")
    error.__cause__ = RuntimeError(reflected)
    agent = SimpleNamespace(
        _named_agent_system_block=ROLE, provider="openrouter", base_url="https://openrouter.ai/api/v1",
        _summarize_api_error=str,
    )
    log_stream_retry(
        agent, kind="drop", error=error, attempt=1, max_attempts=2, mid_tool_call=False,
        diag={"headers": {"x-request-id": reflected}, "http_status": 503},
    )
    assert "http_status=503" in caplog.text
    assert reflected not in caplog.text


def test_named_codex_soft_failure_diagnostics_do_not_describe_the_response(caplog):
    from agent.turn_recovery import describe_invalid_response, validate_response_shape

    reflected = ROLE.splitlines()[0]
    agent = SimpleNamespace(
        _named_agent_system_block=ROLE, api_mode="codex_responses", provider="openai-codex",
        verbose_logging=True, _get_transport=lambda: SimpleNamespace(validate_response=lambda _: False),
        _client_log_context=lambda: "Codex fixture",
    )
    response = SimpleNamespace(status="failed", error={"code": 503, "message": reflected})
    invalid, details = validate_response_shape(agent, response)
    message, _provider, hint = describe_invalid_response(agent, response, 1.0)
    assert invalid and "503" in hint
    assert reflected not in ", ".join((*details, message, caplog.text))
