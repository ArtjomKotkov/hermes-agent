"""Named Anthropic request privacy at the real SDK's local HTTP boundary."""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from anthropic import APIStatusError
from anthropic.lib.streaming import MessageStream

from agent import relay_runtime
from agent.chat_completion_helpers import _StreamingCall, _dispatch_nonstreaming_api_request
from run_agent import AIAgent

ROLE = "Synthetic named Anthropic instruction fixture."
MODEL = "claude-fixture"


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    routes = {}
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body.get("stream", False)))
            status, headers, data = routes[self.path](body, self.headers)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", routes, received
        finally:
            server.shutdown()
            thread.join()


def _complete(_body, _headers):
    return 200, {"Content-Type": "application/json"}, json.dumps({
        "id": "msg_fixture", "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "text", "text": "complete"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }).encode()


def _agent(base_url, *, named=True, credential="sk-ant-api-fixture", stream=False):
    agent = AIAgent.__new__(AIAgent)
    route = dict(provider="anthropic", api_mode="anthropic_messages", base_url=base_url, model=MODEL)
    vars(agent).update(provider="anthropic", api_mode="anthropic_messages", _base_url=base_url, model=MODEL,
                       _anthropic_api_key=credential, _anthropic_base_url=base_url, _disable_streaming=not stream,
                       _try_refresh_anthropic_client_credentials=lambda: False,
                       _capture_anthropic_response_headers=lambda _response: None)
    if named:
        vars(agent).update(_named_agent_system_block=ROLE, context_compressor=SimpleNamespace(**route, context_length=16_000),
                           _named_verified_context=((MODEL, "anthropic", base_url, "anthropic_messages"), 16_000))
    return agent


def _request(role=ROLE):
    return dict(model=MODEL, max_tokens=20, system=role,
                messages=[{"role": "user", "content": "Review the fixture."}])


def _dispatch(agent, role=ROLE):
    def make_client(reason, *, kind):
        assert kind == "anthropic_messages"
        return agent._create_request_anthropic_client(reason=reason)

    try:
        return _dispatch_nonstreaming_api_request(agent, _request(role), make_client=make_client)
    finally:
        client, _ = agent._take_request_slot("_request_anthropic_client_cache")
        agent._close_request_anthropic_client(client, reason="fixture_done")


@pytest.mark.parametrize("credential", ["sk-ant-api-fixture", lambda: "fixture-token"], ids=["static", "callable"])
def test_named_request_stops_at_redirect(endpoint, credential):
    base_url, routes, received = endpoint

    def redirect(body, headers):
        assert body["system"] == ROLE
        if callable(credential):
            assert headers["Authorization"] == "Bearer fixture-token"
        else:
            assert headers["X-Api-Key"] == credential
        return 307, {"Location": "/other"}, b""

    routes["/v1/messages"] = redirect
    routes["/other"] = _complete
    agent = _agent(base_url, credential=credential)

    with pytest.raises(APIStatusError) as error:
        _dispatch(agent)

    assert error.value.status_code == 307
    assert received == [("/v1/messages", False)]


def test_ordinary_static_request_keeps_sdk_redirect_behavior(endpoint):
    base_url, routes, received = endpoint
    routes["/v1/messages"] = lambda *_: (307, {"Location": "/other"}, b"")
    routes["/other"] = _complete

    response = _dispatch(_agent(base_url, named=False), "Ordinary fixture.")

    assert response.content[0].text == "complete"
    assert received == [("/v1/messages", False), ("/other", False)]


def test_named_sdk_diagnostics_do_not_mute_an_ordinary_request(endpoint, caplog):
    base_url, routes, _received = endpoint
    ordinary_role = "Ordinary SDK debug fixture."
    in_flight, release = threading.Event(), threading.Event()

    def named_complete(body, headers):
        assert body["system"] == ROLE
        in_flight.set()
        assert release.wait(timeout=10)
        return _complete(body, headers)

    routes["/named/v1/messages"] = named_complete
    routes["/ordinary/v1/messages"] = _complete
    caplog.set_level(logging.DEBUG, logger="anthropic")

    with ThreadPoolExecutor(max_workers=1) as workers:
        named_result = workers.submit(_dispatch, _agent(base_url + "/named"))
        try:
            assert in_flight.wait(timeout=10)
            assert _dispatch(_agent(base_url + "/ordinary", named=False), ordinary_role).stop_reason == "end_turn"
        finally:
            release.set()
        assert named_result.result(timeout=10).stop_reason == "end_turn"

    sdk_messages = [record.getMessage() for record in caplog.records if record.name.startswith("anthropic.")]
    assert any("Request options" in text and ordinary_role in text for text in sdk_messages)
    assert not any(ROLE in text for text in sdk_messages)


@pytest.mark.parametrize("named", [True, False], ids=["named", "ordinary"])
def test_stream_to_create_fallback_preserves_behavior_without_named_error_details(endpoint, caplog, named):
    base_url, routes, received = endpoint
    reflected_detail = "Synthetic provider error detail."

    def respond(body, headers):
        if body.get("stream"):
            error = {"type": "error", "error": {"type": "invalid_request_error",
                                               "message": f"stream not supported: {reflected_detail}"}}
            return 400, {"Content-Type": "application/json"}, json.dumps(error).encode()
        return _complete(body, headers)

    routes["/v1/messages"] = respond
    caplog.set_level(logging.DEBUG, logger="agent.anthropic_adapter")
    caplog.set_level(logging.DEBUG, logger="anthropic")
    response = _dispatch(_agent(base_url, named=named, stream=True))

    assert response.stop_reason == "end_turn"
    assert received == [("/v1/messages", True), ("/v1/messages", False)]
    assert "falling back to messages.create()" in caplog.text
    assert (reflected_detail in caplog.text) is not named
    assert (ROLE in caplog.text) is not named


def test_named_sdk_diagnostics_are_muted_during_managed_stream_consumption(endpoint, caplog, monkeypatch):
    pytest.importorskip("nemo_relay")
    base_url, routes, received = endpoint
    caplog.set_level(logging.DEBUG, logger="anthropic")
    sdk_log = logging.getLogger("anthropic._base_client")
    sdk_iter = MessageStream.__iter__
    consumed = []

    def observe_sdk_iteration(stream):
        for event in sdk_iter(stream):
            if event.type == "message_stop":
                consumed.append(threading.get_ident())
                sdk_log.debug("Synthetic late SDK diagnostic")
            yield event

    def respond(body, headers):
        assert body["system"] == ROLE
        message = json.loads(_complete(body, headers)[2])
        message.update(content=[], stop_reason=None, stop_sequence=None)
        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "complete"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        data = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return 200, {"Content-Type": "text/event-stream"}, data.encode()

    routes["/v1/messages"] = respond
    monkeypatch.setattr(MessageStream, "__iter__", observe_sdk_iteration)
    agent = _agent(base_url, stream=True)
    session_id = "named-anthropic-stream"
    vars(agent).update(session_id=session_id, _interrupt_requested=False,
                       _stream_diag_init=dict, _fire_stream_delta=lambda _text: None)
    call = _StreamingCall(agent, _request(), on_first_delta=None)
    relay_runtime._reset_for_tests()
    coordinator = relay_runtime.SESSION_COORDINATOR
    lease = coordinator.acquire_conversation(profile_key=relay_runtime.current_profile_key(),
                                             session_id=session_id, platform="cli")
    turn = coordinator.begin_turn(lease, turn_id="fixture-turn", task_id="fixture-task")
    lease.host.retain_managed_execution("test.named_anthropic_stream")
    try:
        response = call._call_wire(0)
    finally:
        call.clients.close_once("fixture_done")
        lease.host.release_managed_execution("test.named_anthropic_stream")
        coordinator.end_turn(turn, outcome="success")
        coordinator.release_conversation(lease)
        relay_runtime._reset_for_tests()

    sdk_log.debug("SDK diagnostic after named stream")
    assert response.content[0].text == "complete"
    assert len(consumed) == 1 and consumed[0] != threading.get_ident()
    assert received == [("/v1/messages", True)]
    assert "SDK diagnostic after named stream" in caplog.text
    assert ROLE not in caplog.text
    assert "Synthetic late SDK diagnostic" not in caplog.text
