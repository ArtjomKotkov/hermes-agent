"""Named-agent admission must settle before leaving child session rows."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.delegate_tool import delegate_task
from tools.registry import registry

_MODEL = "anthropic/claude-sonnet-4.6"
_BASE_URL = "https://openrouter.ai/api/v1"


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps({"model": {
        "default": _MODEL, "base_url": _BASE_URL, "provider": "openrouter",
        "api_mode": "chat_completions", "context_length": 128_000,
    }}), encoding="utf-8")
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **kw: {
        _MODEL: {"context_length": 128_000, "max_completion_tokens": 8192},
    })
    roles = tmp_path / "agents"
    roles.mkdir()
    (roles / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Reviewer\n---\n" + "Require proof. " * 2000,
        encoding="utf-8",
    )
    with open_persistence(profile_scope()) as store:
        seed_session(store, "reservation-parent", "cli")
        seed_session(store, "existing-child", "subagent", parent_session_id="reservation-parent")
        agent = AIAgent(session_id="reservation-parent", api_key="unused-fixture-key",
                         base_url=_BASE_URL, provider="openrouter", api_mode="chat_completions", model=_MODEL,
                         platform="cli", quiet_mode=True, skip_context_files=True,
                         skip_memory=True, enabled_toolsets=["file"], persistence=store)
        try:
            yield agent
        finally:
            agent.close()


def _sessions(store):
    # Query raw rows: browse projections may already hide empty subagent sessions.
    with closing(sqlite3.connect(store.scope.profile_dir / "state.db")) as conn:  # health: allow HX015 -- test reads its temp store
        return conn.execute("SELECT id, source, parent_session_id, ended_at FROM sessions ORDER BY id").fetchall()


@pytest.mark.parametrize("worker_process", [False, True], ids=["scoped-store", "worker-process"])
def test_managed_named_batch_refuses_before_owner_reservation(parent, monkeypatch, worker_process):
    from agent import runtime_session_store
    from tools import delegate_tool as delegation

    if worker_process:
        monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    else:
        monkeypatch.setattr(parent, "_session_db", Mock(spec=runtime_session_store.RuntimeSessionStore))
    reservations = []
    monkeypatch.setattr(delegation, "_open_child_session_db", lambda parent: reservations.append(parent))
    monkeypatch.setattr(AIAgent, "run_conversation", lambda *_a, **_kw: {
        "final_response": "Synthetic report", "completed": True, "api_calls": 1,
    })
    refused = json.loads(delegate_task(tasks=[
        {"goal": "Ordinary sibling first"}, {"goal": "Named review", "agent_profile": "reviewer"},
    ], parent_agent=parent))
    assert "managed worker" in refused.get("error", ""), refused
    assert not reservations
    ordinary = json.loads(delegate_task(tasks=[{"goal": "Ordinary child"}], parent_agent=parent))
    assert ordinary["results"][0]["status"] == "completed", ordinary
    assert reservations == [parent]


def test_refused_mixed_batch_leaves_no_child_session_rows(parent, monkeypatch):
    build = AIAgent.__init__

    def small_context(child, *args, **kwargs):
        build(child, *args, **kwargs)
        child.context_compressor.context_length = 4096

    def unexpected_turn(*args, **kwargs):
        pytest.fail("a refused batch must not start any child turn")

    monkeypatch.setattr(AIAgent, "__init__", small_context)
    monkeypatch.setattr(AIAgent, "run_conversation", unexpected_turn)
    before = _sessions(parent.persistence)
    raw = registry.dispatch("delegate_task", {"tasks": [
        {"goal": "Ordinary first sibling"},
        {"goal": "Review the supplied change", "agent_profile": "reviewer"},
    ]}, parent_agent=parent)
    response = json.loads(raw) if isinstance(raw, str) else raw

    assert "reviewer" in response.get("error", "") and "context window" in response["error"], response
    assert _sessions(parent.persistence) == before


def test_admitted_child_is_readable_at_spawn_and_survives_refused_continue(parent, monkeypatch):
    published, turns = [], []
    store = parent.persistence

    def on_progress(event, *args, **payload):
        if event == "subagent.spawn_requested":
            sid = payload["child_session_id"]
            published.append((sid, session_row(store, sid), conversation(store, sid)))

    def run(child, user_message, **kwargs):
        turns.append((child._subagent_id, child.session_id))
        seed_messages(child.persistence, child.session_id, {"role": "user", "content": user_message},
                      {"role": "assistant", "content": "Synthetic report"})
        return {"final_response": "Synthetic report", "completed": True, "api_calls": 1}

    parent.tool_progress_callback = on_progress
    monkeypatch.setattr(AIAgent, "run_conversation", run)
    spawn = json.loads(delegate_task(tasks=[{"goal": "Review the change", "agent_profile": "reviewer"}],
                                     parent_agent=parent))
    assert spawn["results"][0]["status"] == "completed", spawn
    [(subagent_id, session_id)] = turns
    [(published_id, row, queued_history)] = published
    assert published_id == session_id
    assert (row["source"], row["parent_session_id"], queued_history) == ("subagent", parent.session_id, [])

    # A saved transcript can be left open (for example, after a process crash).
    # Preflight does not own its lifecycle and must not end or delete it.
    store.sessions.reopen(session_id)
    before = _sessions(store)
    history = conversation(store, session_id)
    refused = json.loads(delegate_task(action="continue", subagent_id=subagent_id, message="x" * 140_000,
                                       parent_agent=parent))
    assert "context window" in refused.get("error", ""), refused
    assert turns == [(subagent_id, session_id)]
    assert _sessions(store) == before
    assert conversation(store, session_id) == history
