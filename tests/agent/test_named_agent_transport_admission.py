"""Named-agent admission at the provider request boundary, with no external I/O."""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from anthropic import Anthropic
from openai import OpenAI

from agent.anthropic_adapter import create_anthropic_message
from agent.chat_completion_helpers import _StreamingCall, _dispatch_nonstreaming_api_request
from agent.context_compressor import ContextCompressor
from agent.context_pin import agent_context_marker
from agent.model_metadata import save_context_length
from agent.named_agent_request import NamedAgentRequestError, check_initial_request, check_outbound_request
from hermes_constants import get_hermes_home

ROLE = "The named agent must inspect the complete synthetic diff."
MODEL = "fixture-model"
BASE_URL = "https://fixture.invalid/v1"


def _agent(*, model=MODEL, provider="custom", base_url=BASE_URL, api_mode="chat_completions", window: int | None = None):
    route = dict(model=model, provider=provider, base_url=base_url, api_mode=api_mode)
    if window is not None:
        config = {"model": {"default": model, "provider": provider, "base_url": base_url,
                            "api_mode": api_mode, "context_length": window}}
        (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    return SimpleNamespace(
        **route, _named_agent_system_block=ROLE,
        context_compressor=ContextCompressor(model, provider=provider, base_url=base_url, api_mode=api_mode,
                                             config_context_length=window, quiet_mode=True),
        _anthropic_messages_create=lambda kwargs, client: create_anthropic_message(client, kwargs, prefer_stream=False),
    )


def _sdk_request(api_mode, *, extra):
    if api_mode == "anthropic_messages":
        return dict(model=MODEL, system=ROLE, max_tokens=50,
                    messages=[{"role": "user", "content": "Inspect the fixture."}], extra_body=extra)
    return dict(model=MODEL, messages=[{"role": "system", "content": ROLE},
                                      {"role": "user", "content": "Inspect the fixture."}], extra_body=extra)


@pytest.mark.parametrize(("sdk", "api_mode", "extra"), [
    (OpenAI, "chat_completions", {"model": "different-fixture-model"}),
    (OpenAI, "chat_completions", {"messages": [{"role": "user", "content": "Replacement fixture"}]}),
    (OpenAI, "chat_completions", {"models": ["different-fixture-model"]}),
    (Anthropic, "anthropic_messages", {"system": "Replacement fixture"}),
])
def test_named_agent_refuses_sdk_body_replacement_before_http(sdk, api_mode, extra):
    agent = _agent(api_mode=api_mode, window=10_000)

    def unexpected_http(request):
        body = json.loads(request.content)
        assert all(body[key] == value for key, value in extra.items())
        pytest.fail(f"SDK sent a conflicting field: {extra.keys()}")

    sdk_base = BASE_URL.removesuffix("/v1") if sdk is Anthropic else BASE_URL
    with sdk(api_key="test-key", base_url=sdk_base, max_retries=0,
             http_client=httpx.Client(transport=httpx.MockTransport(unexpected_http))) as client:
        with pytest.raises(NamedAgentRequestError, match="extra_body"):
            _dispatch_nonstreaming_api_request(agent, _sdk_request(api_mode, extra=extra), make_client=lambda *_a, **_kw: client)


def test_named_anthropic_accepts_sdk_base_before_its_messages_suffix():
    api_mode = "anthropic_messages"
    agent = _agent(api_mode=api_mode, window=10_000)
    sent = []

    def respond(request):
        sent.append((request.url.path, json.loads(request.content)["system"]))
        return httpx.Response(200, json={"id": "fixture", "type": "message", "role": "assistant",
                                         "content": [], "stop_reason": "end_turn", "model": MODEL,
                                         "usage": {"input_tokens": 10, "output_tokens": 0}})

    with Anthropic(api_key="test-key", base_url=BASE_URL.removesuffix("/v1"), max_retries=0,
                   http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        _dispatch_nonstreaming_api_request(agent, _sdk_request(api_mode, extra={}), make_client=lambda *_a, **_kw: client)
    assert sent == [("/v1/messages", ROLE)]


def test_named_agent_keeps_openrouter_provider_preferences(monkeypatch):
    from agent import model_metadata

    base_url = "https://openrouter.ai/api/v1"
    model = "fixture/vendor-model"

    def unexpected_catalog(*_a, **_kw):
        pytest.fail("Pinned OpenRouter admission must not query the catalog")

    monkeypatch.setattr(model_metadata.model_metadata_http, "get", unexpected_catalog)
    agent = _agent(model=model, provider="openrouter", base_url=base_url, window=10_000)
    routing = {"order": ["fixture-provider"], "allow_fallbacks": False}
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "fixture", "choices": []})

    with OpenAI(api_key="test-key", base_url=base_url, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        _dispatch_nonstreaming_api_request(
            agent, {**_sdk_request(agent.api_mode, extra={"provider": routing}), "model": model},
            make_client=lambda *_a, **_kw: client,
        )


    assert len(bodies) == 1
    assert bodies[0]["provider"] == routing
    assert bodies[0]["messages"][0]["content"] == ROLE


@pytest.mark.parametrize("provider,base_url", [
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("openrouter", "https://mirror.invalid/v1"),
    ("custom", "https://openrouter.ai/api/v1/optional"),
])
def test_named_openrouter_without_pin_never_consults_catalog(monkeypatch, provider, base_url):
    from agent import model_metadata

    model = "fixture/vendor-model"
    recorded = {model: {"context_length": 131_072}}
    monkeypatch.setattr(model_metadata, "_model_metadata_cache", recorded)
    monkeypatch.setattr(model_metadata, "_model_metadata_cache_time", model_metadata.time.time())
    monkeypatch.setattr(model_metadata, "_save_model_metadata_disk_cache", lambda _cache: None)
    requests = []

    def catalog(url, **_):
        requests.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": [
            {"id": model, "context_length": 131_072},
        ]})

    monkeypatch.setattr(model_metadata.model_metadata_http, "get", catalog)
    agent = _agent(model=model, provider=provider, base_url=base_url)
    with pytest.raises(NamedAgentRequestError, match="context window"):
        check_outbound_request(agent, {**_sdk_request(agent.api_mode, extra={}), "model": model})
    agent._build_system_prompt = lambda _message: pytest.fail("prompt built before validating the route pin")
    with pytest.raises(NamedAgentRequestError, match="context window"):
        check_initial_request(agent, "Review the fixture", None)
    assert not requests
    assert model_metadata.fetch_model_metadata() is recorded  # Ordinary display keeps its last-known value.



@pytest.fixture
def endpoint():
    routes = {}

    class ModelsEndpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in routes:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": routes[self.path]}).encode())

        def do_POST(self):
            respond = routes.get(f"POST:{self.path}")
            if respond is None:
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(respond(body)).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), ModelsEndpoint) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", routes
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("declared_provider", ["openrouter", "or"])
@pytest.mark.parametrize("pin", ["none", "exact", "other-provider", "generic-custom", "direct-openai", "alias-unpinned",
                                 "alias-pinned", "inherited-unpinned", "inherited-pinned", "inherited-explicit"])
def test_named_declared_openrouter_mirror_with_explicit_key_requires_pin(endpoint, monkeypatch, declared_provider, pin):
    from agent import context_compressor, model_metadata
    from run_agent import AIAgent
    from tools.delegate_tool import delegate_task

    root, routes = endpoint
    base_url, model = f"{root}/mirror/v1", "vendor/reviewer-fixture"
    routes["/mirror/v1/models"] = [{"id": model, "context_length": 131_072}]
    received = []

    def complete(body):
        received.append(body)
        return {"id": "child-fixture", "model": model, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Review complete"}, "finish_reason": "stop"},
        ]}

    routes["POST:/mirror/v1/chat/completions"] = complete
    config: dict[str, Any] = {"delegation": {"model": model, "provider": declared_provider, "base_url": base_url,
                             "api_key": "mirror-fixture-key", "api_mode": "chat_completions"}}
    if pin in ("exact", "generic-custom", "direct-openai"):
        configured_provider = {"exact": declared_provider, "generic-custom": "custom", "direct-openai": "openai"}[pin]
        config["model"] = {"default": model, "provider": configured_provider, "base_url": base_url,
                           "api_mode": "chat_completions", "context_length": 131_072}
    if pin == "other-provider":
        config["custom_providers"] = [{"name": "Unrelated vendor", "base_url": base_url,
                                       "models": {model: {"context_length": 131_072}}}]
    home = get_hermes_home()
    if pin.startswith(("alias-", "inherited-")):
        config["delegation"] = {} if pin.startswith("inherited-") else {"profile": "test-same-profile"}
        config["model_aliases"] = {"mirror-alias": {"model": model, "provider": declared_provider, "base_url": base_url,
                                                     "api_key": "mirror-fixture-key"}}
        config["model"] = {"default": "mirror-alias", "provider": "custom", "api_mode": "chat_completions",
                           **({"context_length": 131_072} if pin in ("alias-pinned", "inherited-pinned") else {})}
        if pin == "inherited-explicit":
            config["model"]["default"] = "different-default-fixture"
        # Bypass only profile-name lookup. The actual resolver and full launch stay real.
        monkeypatch.setattr("tools.delegate_tool_routes._profile_home", lambda name: home)
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    role_dir = home / "agents"
    role_dir.mkdir()
    (role_dir / "reviewer.md").write_text("---\nname: reviewer\ndescription: Review fixture\n---\n" + ROLE, encoding="utf-8")
    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda _child: False)
    parent_route: dict[str, Any] = {"model": "parent-fixture", "provider": "custom", "base_url": f"{root}/parent/v1",
                    "api_key": "parent-fixture-key", "api_mode": "chat_completions"}
    if pin.startswith("inherited-"):
        from hermes_cli.model_switch import resolve_startup_model_route
        from hermes_cli.runtime_provider import resolve_runtime_provider

        startup = resolve_startup_model_route("mirror-alias", alias_config=config)
        assert startup is not None and startup.provider == "custom"
        resolved = resolve_runtime_provider(requested=startup.provider, explicit_base_url=startup.base_url,
                                            explicit_api_key=startup.api_key, target_model=startup.model)
        parent_route = {key: resolved[key] for key in parent_route if key != "model"}
        parent_route.update(model=startup.model, requested_provider=resolved["requested_provider"],
                            delegate_declared_provider=getattr(startup, "declared_provider", None))
    parent = AIAgent(session_id="mirror-parent", **parent_route, quiet_mode=True, platform="cli",
                     skip_context_files=True, skip_memory=True, enabled_toolsets=["file"], save_trajectories=False)
    catalog_attempts = []
    effective_pins = []
    get = model_metadata.model_metadata_http.get
    get_length = context_compressor.get_model_context_length

    def observe(url, *args, **kwargs):
        catalog_attempts.append(url)
        return get(url, *args, **kwargs)

    def observe_window(model_id, **kwargs):
        if model_id == model:
            effective_pins.append(kwargs.get("config_context_length"))
        return get_length(model_id, **kwargs)

    monkeypatch.setattr(model_metadata.model_metadata_http, "get", observe)
    monkeypatch.setattr(context_compressor, "get_model_context_length", observe_window)
    try:
        result = json.loads(delegate_task(tasks=[{"goal": "Review the supplied patch", "agent_profile": "reviewer"}],
                                          parent_agent=parent))
        has_exact_pin = pin in ("exact", "alias-pinned", "inherited-pinned")
        if has_exact_pin:
            assert result["results"][0]["summary"] == "Review complete", result
            assert len(received) == 1 and ROLE in received[0]["messages"][0]["content"]
        else:
            assert "explicitly configured context window" in result.get("error", ""), result
            assert not received
        assert not catalog_attempts
        assert effective_pins == ([131_072] if has_exact_pin else [])
    finally:
        parent.close()


def test_named_openrouter_profile_checks_pin_without_startup_catalog(endpoint, monkeypatch):
    from agent import agent_init
    from hermes_cli import models
    import run_agent
    from tools.delegate_tool import delegate_task

    root, routes = endpoint
    model, base_url = "vendor/profile-fixture", f"{root}/profile/v1"
    config = {"model": {"default": model, "provider": "openrouter", "base_url": base_url},
              "delegation": {"profile": "test-same-profile"}}
    routes["/profile/v1/models"] = [{"id": model, "context_length": 131_072}]
    home = get_hermes_home()
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (home / "agents").mkdir()
    (home / "agents" / "reviewer.md").write_text("---\nname: reviewer\ndescription: Review fixture\n---\n" + ROLE,
                                                encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "loopback-profile-key")
    monkeypatch.setattr("tools.delegate_tool_routes._profile_home", lambda _name: home)
    parent = run_agent.AIAgent(model="parent-fixture", provider="custom", base_url=f"{root}/parent/v1", api_key="parent-key",
                     api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=["file"])
    catalog = []
    prewarming = threading.Event()
    monkeypatch.setattr(run_agent, "_openrouter_prewarm_done", prewarming)
    monkeypatch.setattr(agent_init, "fetch_model_metadata", lambda: None)

    def model_ids():
        catalog.append(model)
        return [model]

    monkeypatch.setattr(models, "model_ids", model_ids)
    try:
        result = json.loads(delegate_task(tasks=[{"goal": "Review the fixture", "agent_profile": "reviewer"}], parent_agent=parent))
        assert "explicitly configured context window" in result.get("error", ""), result
        assert not catalog
        assert not prewarming.is_set()
    finally:
        parent.close()


@pytest.mark.parametrize("provider", ["openai", "or"])
def test_named_openrouter_host_requires_pin_declared_for_openrouter(provider):
    base_url, model = "https://openrouter.ai/api/v1", "vendor/fixture"
    agent = _agent(model=model, provider="custom", base_url=base_url, window=131_072)
    agent._delegate_declared_provider = provider
    config = {"model": {"default": "route-alias", "context_length": 131_072, "api_mode": "chat_completions"},
              "model_aliases": {"route-alias": {"model": model, "provider": provider, "base_url": base_url}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    request = {**_sdk_request(agent.api_mode, extra={}), "model": model}
    if provider == "or":
        check_outbound_request(agent, request)
    else:
        with pytest.raises(NamedAgentRequestError, match="explicitly configured context window"):
            check_outbound_request(agent, request)


@pytest.mark.parametrize("mode", [None, "chat_completions"])
def test_named_openrouter_pin_does_not_fetch_provider_metadata(monkeypatch, mode):
    from agent import models_dev

    base_url, model = "https://mirror.invalid/v1", "vendor/fixture"
    agent = _agent(model=model, provider="custom", base_url=base_url, window=131_072)
    agent._delegate_declared_provider = "or"
    config = {"model": {"default": model, "provider": "or", "base_url": base_url, "context_length": 131_072}}
    if mode is not None:
        config["model"]["api_mode"] = mode
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    lookups = []

    def read_provider(provider, *, allow_network=True):
        lookups.append(allow_network)

    monkeypatch.setattr(models_dev, "get_provider_info", read_provider)
    check_outbound_request(agent, {**_sdk_request(agent.api_mode, extra={}), "model": model})
    assert not any(lookups)


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
@pytest.mark.parametrize("explicit", [False, True], ids=["task-route", "explicit-route"])
def test_named_route_rejects_raw_query_before_provider_resolution(endpoint, monkeypatch, named, explicit):
    from run_agent import AIAgent
    from tools import delegate_tool_config
    from tools.delegate_tool import delegate_task

    root, _routes = endpoint
    query = "synthetic-query-value"
    config = {"delegation": {"provider": "google-vertex", "base_url": f"{root}/proxy?tag={query}"}}
    home = get_hermes_home()
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (home / "agents").mkdir()
    (home / "agents" / "reviewer.md").write_text("---\nname: reviewer\ndescription: Review fixture\n---\n" + ROLE,
                                                encoding="utf-8")
    calls = []

    def resolve(values, _overrides, explicit_base_url):
        calls.append(explicit_base_url)
        return {"provider": values["provider"], "api_mode": "chat_completions", "base_url": root + "/vertex"}

    monkeypatch.setattr(delegate_tool_config, "_runtime_provider_credentials", resolve)
    parent = AIAgent(model="parent-fixture", provider="custom", base_url=f"{root}/parent/v1", api_key="test-key",
                     api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True)
    try:
        task = {"goal": "Review the fixture", **({"agent_profile": "reviewer"} if named else {})}
        error = json.loads(delegate_task(tasks=[task], parent_agent=parent,
                                         credentials_cfg=config["delegation"] if explicit else None))["error"]
        if named:
            assert "query" in error and query not in error and not calls
        else:
            assert "does not accept delegation.base_url" in error and len(calls) == 1
    finally:
        parent.close()


@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
def test_named_route_checks_config_endpoint_before_runtime_logs_it(endpoint, monkeypatch, caplog, named):
    from run_agent import AIAgent
    from tools.delegate_tool import delegate_task

    root, routes = endpoint
    query = "synthetic-selected-query-value"
    model = "indirect-child-fixture"
    config = {"delegation": {"provider": "custom", "model": model}, "model": {
        "default": model, "provider": "custom", "api_mode": "codex_responses", "api_key": "loopback-key",
        "base_url": f"{root}/indirect/v1?fixture={query}",
    }}

    def complete(body):
        return {"id": "child-fixture", "model": model, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Ordinary fixture complete"}, "finish_reason": "stop"},
        ]}

    routes[f"POST:/indirect/v1/chat/completions?fixture={query}"] = complete
    home = get_hermes_home()
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (home / "agents").mkdir()
    (home / "agents" / "reviewer.md").write_text("---\nname: reviewer\ndescription: Review fixture\n---\n" + ROLE,
                                                encoding="utf-8")
    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda _child: False)
    parent = AIAgent(model="parent-fixture", provider="custom", base_url=f"{root}/parent/v1", api_key="test-key",
                     api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=["file"])
    try:
        task = {"goal": "Review the fixture", **({"agent_profile": "reviewer"} if named else {})}
        with caplog.at_level(logging.INFO, logger="hermes_cli.runtime_provider"):
            # The already-running parent's diagnostics are not part of the named resolution.
            caplog.clear()
            result = json.loads(delegate_task(tasks=[task], parent_agent=parent))
        if named:
            assert "query" in result["error"]
            assert query not in result["error"] and query not in caplog.text
        else:
            assert result["results"][0]["summary"] == "Ordinary fixture complete", result
            assert "Ignoring persisted custom api_mode" in caplog.text
    finally:
        parent.close()


@pytest.mark.parametrize("overridden", [False, True], ids=["selected-query", "overridden-query"])
@pytest.mark.parametrize("has_default", [True, False], ids=["global-model", "delegation-model-only"])
@pytest.mark.parametrize("inherit_model", [False, True], ids=["configured-model", "parent-model"])
def test_named_azure_checks_only_the_selected_endpoint(endpoint, monkeypatch, overridden, has_default, inherit_model):
    from run_agent import AIAgent
    from tools.delegate_tool import delegate_task

    root, routes = endpoint
    model = "azure-fixture"
    dirty = f"{root}/configured/v1?fixture=synthetic-unused-query"
    delegation = {"provider": "azure-foundry"}
    if not inherit_model:
        delegation["model"] = model
    if overridden:
        delegation["base_url"] = f"{root}/selected/v1"
    config = {"delegation": delegation, "model": {
        "default": model if has_default else "", "provider": "azure-foundry", "api_mode": "chat_completions", "base_url": dirty,
    }}
    routes["/selected/v1/models"] = [{"id": model, "context_length": 131_072}]
    received = []

    def complete(body):
        received.append(body)
        return {"id": "azure-fixture-response", "model": model, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Selected fixture complete"}, "finish_reason": "stop"},
        ]}

    routes["POST:/selected/v1/chat/completions"] = complete
    home = get_hermes_home()
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (home / "agents").mkdir()
    (home / "agents" / "reviewer.md").write_text("---\nname: reviewer\ndescription: Review fixture\n---\n" + ROLE,
                                                encoding="utf-8")
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "loopback-azure-key")
    if overridden:
        monkeypatch.setattr("hermes_cli.runtime_provider._auto_detect_local_model",
                            lambda *_: pytest.fail("looked up a known model on the unused endpoint"))
    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda _child: False)
    parent = AIAgent(model=model if inherit_model else "parent-fixture", provider="custom", base_url=f"{root}/parent/v1", api_key="parent-key",
                     api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=["file"])
    try:
        result = json.loads(delegate_task(tasks=[{"goal": "Review the fixture", "agent_profile": "reviewer"}], parent_agent=parent))
        if overridden:
            assert result["results"][0]["summary"] == "Selected fixture complete", result
            assert len(received) == 1 and ROLE in received[0]["messages"][0]["content"]
            if inherit_model and not has_default:
                config["model"]["base_url"] = dirty.split("?", 1)[0]
                (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
                clean = json.loads(delegate_task(tasks=[{"goal": "Review the fixture", "agent_profile": "reviewer"}], parent_agent=parent))
                assert clean["results"][0]["summary"] == "Selected fixture complete", clean
        else:
            assert "query" in result.get("error", "") and "synthetic-unused-query" not in result["error"]
            assert not received
    finally:
        parent.close()


@pytest.mark.parametrize("legacy_cache", [False, True])
def test_unadvertised_custom_window_is_not_verified_by_family_or_cache(endpoint, legacy_cache):
    root, routes = endpoint
    model, base_url = "webim-claude-fixture", f"{root}/webim/v1"
    routes["/webim/v1/models"] = [{"id": model}]
    if legacy_cache:
        save_context_length(model, base_url, 131_072)
    agent = _agent(model=model, base_url=base_url, window=None)

    # Ordinary compression still has a number and the UI need not relabel the catalog fallback.
    assert agent.context_compressor.context_length > 0
    assert agent_context_marker(agent) == ""
    with pytest.raises(NamedAgentRequestError, match="Cannot verify the model context window"):
        check_outbound_request(agent, {**_sdk_request(agent.api_mode, extra={}), "model": model})


@pytest.mark.parametrize("same_model", [False, True])
def test_named_window_requires_exact_route_and_model_metadata(endpoint, same_model):
    root, routes = endpoint
    model = "webim-claude-fixture"
    if same_model:
        routes["/webim/v1/models"] = [{"id": model, "context_length": 131_072}]
    else:
        routes["/webim/v1/models"] = [{"id": model + "-different", "context_length": 131_072}]
    routes["/other/v1/models"] = [{"id": model, "context_length": 131_072}]
    other = _agent(model=model, base_url=f"{root}/other/v1", window=None)
    agent = _agent(model=model, base_url=f"{root}/webim/v1", window=None)
    request = {**_sdk_request(agent.api_mode, extra={}), "model": model}
    check_outbound_request(other, request)

    if same_model:
        assert agent.context_compressor.context_length == 131_072
        check_outbound_request(agent, request)
    else:
        with pytest.raises(NamedAgentRequestError, match="Cannot verify the model context window"):
            check_outbound_request(agent, request)


@pytest.mark.parametrize(("axis", "value"), [("provider", "custom:other"), ("api_mode", "anthropic_messages")])
def test_named_window_pin_cannot_follow_a_route_switch(axis, value):
    agent = _agent(window=10_000)
    check_outbound_request(agent, _sdk_request(agent.api_mode, extra={}))
    setattr(agent, axis, value)
    agent.context_compressor.update_model(agent.model, agent.context_compressor.context_length, base_url=agent.base_url,
                                          provider=agent.provider, api_mode=agent.api_mode)

    with pytest.raises(NamedAgentRequestError, match="context window"):
        check_outbound_request(agent, _sdk_request(agent.api_mode, extra={}))


def test_named_window_pin_does_not_authorize_another_request_client_endpoint():
    agent = _agent(window=10_000)
    replacement = "https://fixture.invalid/other/v1"

    def unexpected_http(request):
        assert request.url.path == "/other/v1/chat/completions"
        pytest.fail("The client used a different endpoint from the verified route")

    with OpenAI(api_key="test-key", base_url=replacement, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(unexpected_http))) as client:
        with pytest.raises(NamedAgentRequestError, match="context window"):
            _dispatch_nonstreaming_api_request(agent, _sdk_request(agent.api_mode, extra={}), make_client=lambda *_a, **_kw: client)


@pytest.mark.parametrize("where", ["client-default", "request-override"])
@pytest.mark.parametrize("named", [False, True], ids=["ordinary", "named"])
def test_named_openrouter_pin_does_not_cover_sdk_query_parameters(where, named):
    base_url, model = "https://openrouter.ai/api/v1", "vendor/fixture"
    agent = _agent(model=model, provider="openrouter", base_url=base_url, window=10_000)
    if not named:
        del agent._named_agent_system_block
    request = {**_sdk_request(agent.api_mode, extra={}), "model": model}
    query = {"route": "alternate-fixture"}
    if where == "request-override":
        request["extra_query"] = query
    calls = []

    def serve(http_request):
        calls.append(http_request.url.params["route"])
        return httpx.Response(200, json={"id": "fixture", "choices": []})

    with OpenAI(api_key="test-key", base_url=base_url, max_retries=0,
                default_query=query if where == "client-default" else None,
                http_client=httpx.Client(transport=httpx.MockTransport(serve))) as client:
        send = lambda: _dispatch_nonstreaming_api_request(agent, request, make_client=lambda *_a, **_kw: client)
        if named:
            with pytest.raises(NamedAgentRequestError, match="query") as refused:
                send()
            assert not calls and "alternate-fixture" not in str(refused.value)
        else:
            send()
            assert calls == ["alternate-fixture"]


def test_named_openrouter_rejects_sdk_normalized_query_before_building_prompt(monkeypatch):
    from run_agent import AIAgent

    base_url, model = "https://openrouter.ai/api/v1", "vendor/fixture"
    _agent(model=model, provider="openrouter", base_url=base_url, window=10_000)
    agent = AIAgent(model=model, provider="openrouter", base_url=base_url + "?route=alternate-fixture",
                    api_key="test-key", api_mode="chat_completions", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=["file"])
    try:
        assert agent.base_url == base_url and agent._client_kwargs["default_query"] == {"route": "alternate-fixture"}
        agent._named_agent_system_block = ROLE
        monkeypatch.setattr(agent, "_build_system_prompt", lambda _message: pytest.fail("query reached prompt assembly"))
        with pytest.raises(NamedAgentRequestError, match="query") as refused:
            check_initial_request(agent, "Review the fixture", None)
        assert "alternate-fixture" not in str(refused.value)
    finally:
        agent.close()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("output_kwargs", [
    {},  # The native client sends a cap even with no cap in the checked kwargs.
    {"max_tokens": 100, "extra_body": {"thinkingConfig": {"thinkingBudget": 100}}},
])
def test_named_gemini_refuses_implicit_or_thinking_output_cap_before_http(streaming, output_kwargs):
    from plugins.model_providers.google.native_adapter import GeminiNativeClient

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    agent = _agent(model="gemini-2.5-flash", provider="gemini", base_url=base_url, window=32_000)
    request = {**_sdk_request(agent.api_mode, extra={}), "model": agent.model, **output_kwargs}

    def unexpected_http(http_request):
        body = json.loads(http_request.content)
        assert body["generationConfig"]["maxOutputTokens"] > agent.context_compressor.context_length
        pytest.fail("Native Gemini sent an output cap larger than the verified window")

    with GeminiNativeClient(api_key="test-key", base_url=base_url,
                            http_client=httpx.Client(transport=httpx.MockTransport(unexpected_http))) as client:
        with pytest.raises(NamedAgentRequestError, match="do not fit the model context window"):
            if streaming:
                agent._create_request_openai_client = lambda **_kw: client
                agent._touch_activity = lambda _activity: None
                stream_call = SimpleNamespace(agent=agent, clients=SimpleNamespace(set_client=lambda value: value), last_chunk_time={})
                list(_StreamingCall._open_chat_stream(stream_call, {**request, "stream": True}))
            else:
                _dispatch_nonstreaming_api_request(agent, request, make_client=lambda *_a, **_kw: client)


def test_named_gemini_can_send_long_decode_when_effective_cap_fits():
    from plugins.model_providers.google.native_adapter import GeminiNativeClient

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    agent = _agent(model="gemini-4-pro", provider="gemini", base_url=base_url, window=120_000)
    request = {**_sdk_request(agent.api_mode, extra={"max_output_tokens": 100_000}), "model": agent.model, "max_tokens": 500}
    caps = []

    def handle(http_request):
        caps.append(json.loads(http_request.content)["generationConfig"]["maxOutputTokens"])
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}]})

    with GeminiNativeClient(api_key="test-key", base_url=base_url,
                            http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        _dispatch_nonstreaming_api_request(agent, request, make_client=lambda *_a, **_kw: client)
    assert caps == [100_000]


def test_native_gemini_malformed_stream_frame_does_not_log_content(caplog):
    from plugins.model_providers.google.native_adapter import GeminiNativeClient

    reflected = "Synthetic role content that must not be logged"
    frame = {"candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}]}

    def serve(request):
        assert reflected in request.content.decode()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              text=f"data: {reflected}\n\ndata: {json.dumps(frame)}\n\ndata: [DONE]\n\n")

    with GeminiNativeClient(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(serve))) as client:
        with caplog.at_level(logging.DEBUG, logger="plugins.model_providers.google.native_adapter"):
            chunks = list(client.chat.completions.create(model="gemini-2.5-flash", stream=True, messages=[
                {"role": "system", "content": reflected}, {"role": "user", "content": "Review fixture"},
            ]))
    assert any(getattr(choice.delta, "content", None) == "done" for chunk in chunks for choice in chunk.choices)
    assert "Non-JSON Gemini SSE line" in caplog.text
    assert reflected not in caplog.text


@pytest.mark.parametrize("change", ["no-model", "unused-system-field", "developer-as-user"])
def test_named_gemini_requires_actual_model_and_instruction_carriers(change):
    from plugins.model_providers.google.native_adapter import GeminiNativeClient

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    agent = _agent(model="gemini-2.5-flash", provider="gemini", base_url=base_url, window=120_000)
    request = {**_sdk_request(agent.api_mode, extra={}), "model": agent.model, "max_tokens": 100}
    if change == "no-model":
        del request["model"]
    elif change == "unused-system-field":
        request["system"] = ROLE
        request["messages"].pop(0)
    else:
        request["messages"][0]["role"] = "developer"

    def unexpected_http(http_request):
        if change == "no-model":
            assert f"/models/{agent.model}:" not in http_request.url.path
        else:
            assert "systemInstruction" not in json.loads(http_request.content)
        pytest.fail(f"Native Gemini sent the request without the checked {change} carrier")

    with GeminiNativeClient(api_key="test-key", base_url=base_url,
                            http_client=httpx.Client(transport=httpx.MockTransport(unexpected_http))) as client:
        with pytest.raises(NamedAgentRequestError, match="changed models|system instructions"):
            _dispatch_nonstreaming_api_request(agent, request, make_client=lambda *_a, **_kw: client)
