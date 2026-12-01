"""Named role instructions cross the system-message boundary, not the task message."""

import json

import pytest

from run_agent import AIAgent
from tools.delegate_tool import delegate_task

ROLE = 'Inspect the entire synthetic diff.\n  Proof required.\n\n'


@pytest.fixture(autouse=True)
def openrouter_fixture_window(tmp_path):
    (tmp_path / 'config.yaml').write_text(json.dumps({'model': {
        'default': 'anthropic/claude-sonnet-4.6', 'provider': 'openrouter',
        'base_url': 'https://openrouter.ai/api/v1', 'api_mode': 'chat_completions',
        'context_length': 1_000_000,
    }}), encoding='utf-8')


def test_named_and_ordinary_children_get_separate_system_messages(tmp_path, monkeypatch):
    from agent.turn_context import build_api_messages

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    directory = tmp_path / 'agents'
    directory.mkdir()
    (directory / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    seen = {}

    def capture(child, user_message, **kwargs):
        child._current_turn_timestamp = 0
        rows, system = build_api_messages(
            child, [{"role": "user", "content": user_message}], current_turn_user_idx=0,
            ext_prefetch_cache=None, plugin_user_context=None, moa_config=None,
            active_system_prompt=child._build_system_prompt(None),
        )
        seen[user_message] = (rows, system)
        return {'final_response': 'Result', 'completed': True, 'api_calls': 1}

    monkeypatch.setattr(AIAgent, 'run_conversation', capture)
    parent = AIAgent(session_id='parent-named', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    try:
        failed = json.loads(delegate_task(tasks=[{'goal': 'No fallback', 'agent_profile': 'missing'}], parent_agent=parent))
        assert 'missing' in failed.get('error', '')
        assert not seen
        result = json.loads(delegate_task(tasks=[
            {'goal': 'Review the whole diff', 'context': 'Target branch is main', 'agent_profile': 'reviewer'},
            {'goal': 'Summarize the baseline'},
        ], parent_agent=parent))
        assert 'error' not in result, result
        named = next((item for key, item in seen.items() if 'Review the whole diff' in key), None)
        unnamed = next((item for key, item in seen.items() if 'Summarize the baseline' in key), None)
        assert named is not None and unnamed is not None, seen.keys()
        assert ROLE in named[1] and ROLE not in unnamed[1]
        assert ROLE not in named[0][-1]['content'] and 'Target branch is main' in named[0][-1]['content']
        assert result['results'][0]['agent_definition']['name'] == 'reviewer'
        assert 'agent_definition' not in result['results'][1]
    finally:
        parent.close()


def test_named_agent_refuses_a_model_window_that_cannot_fit(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + 'require proof. ' * 2000, encoding="utf-8")
    parent = AIAgent(session_id='budget-parent', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    original = AIAgent.__init__
    invoked = []
    notices = []
    parent.tool_progress_callback = lambda event, *_a, **_kw: notices.append(event)

    def small_context(child, *args, **kwargs):
        original(child, *args, **kwargs)
        child.context_compressor.context_length = 4096

    monkeypatch.setattr(AIAgent, '__init__', small_context)
    monkeypatch.setattr(AIAgent, 'run_conversation', lambda *_a, **_k: invoked.append(True))
    try:
        result = json.loads(delegate_task(tasks=[{'goal': 'Ordinary sibling'},
                                                  {'goal': 'Review the supplied change', 'agent_profile': 'reviewer'}], parent_agent=parent))
        assert 'reviewer' in result.get('error', '') and 'context window' in result['error'], result
        assert invoked == []
        assert 'subagent.spawn_requested' not in notices
        assert not list(tmp_path.rglob('manifest.json'))
    finally:
        parent.close()


def test_request_diagnostics_never_dump_a_named_child_prompt(tmp_path, monkeypatch):
    from openai import BadRequestError
    import httpx

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    parent = AIAgent(session_id='dump-parent', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)

    def fail_at_provider(child, api_kwargs, **kwargs):
        request = httpx.Request('POST', 'https://openrouter.ai/api/v1/chat/completions')
        response = httpx.Response(400, request=request, json={'error': 'invalid request'})
        raise BadRequestError('invalid request', response=response, body={'error': 'invalid request'})

    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda child: False)
    monkeypatch.setattr(AIAgent, '_interruptible_api_call', fail_at_provider)
    try:
        for goal, task in [('Check the named request', {'agent_profile': 'reviewer'}), ('Check the ordinary request', {})]:
            out = json.loads(delegate_task(tasks=[{'goal': goal, **task}], parent_agent=parent))
            assert out['results'][0]['status'] == 'failed', out
        dumps = [json.loads(path.read_text(encoding="utf-8-sig")) for path in tmp_path.rglob('request_dump_*.json')]
        assert dumps, 'ordinary children still retain request diagnostics'
        dumped = json.dumps(dumps)
        assert 'Check the ordinary request' in dumped
        assert 'Check the named request' not in dumped and 'Inspect the entire synthetic diff' not in dumped
    finally:
        parent.close()


def test_named_agent_refuses_acp_but_ordinary_child_can_use_it(tmp_path, monkeypatch):
    from tools import delegate_tool as delegation

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    parent = AIAgent(session_id='acp-parent', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    import sys
    original_route = delegation._resolve_child_runtime
    done = []

    def acp_route(*args, **kwargs):
        rt = original_route(*args, **kwargs)
        return {**rt, 'base_url': 'acp://fixture', 'acp_command': sys.executable}

    def completed(child, user_message, **kwargs):
        done.append(user_message)
        return {'final_response': 'Result', 'completed': True, 'api_calls': 1}

    monkeypatch.setattr(AIAgent, 'run_conversation', completed)
    monkeypatch.setattr(delegation, '_resolve_child_runtime', acp_route)
    try:
        rejected = json.loads(delegate_task(tasks=[{'goal': 'Check the named request', 'agent_profile': 'reviewer'}], parent_agent=parent))
        assert 'ACP' in rejected.get('error', '') and not done, rejected
        result = json.loads(delegate_task(tasks=[{'goal': 'Check the ordinary request'}], parent_agent=parent))
        assert result['results'][0]['status'] == 'completed'
        assert done == ['Check the ordinary request']
    finally:
        parent.close()


def test_named_final_transport_rechecks_context_and_refuses_changed_route(tmp_path, monkeypatch):
    from hermes_cli import middleware

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    parent = AIAgent(session_id='wire-parent', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    sent = []
    mode = 'oversize'

    def mutate(request, send, **kwargs):
        if mode == 'oversize':
            request = {**request, 'messages': [*request['messages'], {'role': 'user', 'content': 'x' * 1_200_000}]}
        else:
            request = {**request, 'model': 'a-different-unverified-model'}
        return send(request)

    def record(child, request, **kwargs):
        sent.append(request)
        raise AssertionError('inference must not run for a rejected wire request')

    monkeypatch.setattr(middleware, 'run_llm_execution_middleware', mutate)
    monkeypatch.setattr("agent.turn_api_call._should_stream", lambda child: False)
    monkeypatch.setattr(AIAgent, '_interruptible_api_call', record)
    try:
        for mode, detail in [('oversize', 'do not fit'), ('model-change', 'changed models')]:
            result = json.loads(delegate_task(tasks=[{'goal': 'Try the checked transport', 'agent_profile': 'reviewer'}],
                                              parent_agent=parent))
            row = result['results'][0]
            assert row['status'] == 'failed' and detail in row['summary'], row
        assert not sent
    finally:
        parent.close()


def test_named_spawn_accounts_for_prefills_and_native_images(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    parent = AIAgent(session_id='multimodal-parent', api_key='test-key', base_url='https://openrouter.ai/api/v1',
                     provider='openrouter', api_mode='chat_completions', model='anthropic/claude-sonnet-4.6',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    original = AIAgent.__init__
    sends = []

    def capped(child, *args, **kwargs):
        original(child, *args, **kwargs)
        child.context_compressor.context_length = 32_000

    monkeypatch.setattr(AIAgent, '__init__', capped)
    monkeypatch.setattr(AIAgent, 'run_conversation', lambda *_a, **_kw: sends.append(True))
    monkeypatch.setattr('agent.image_routing.decide_image_input_mode', lambda *_a, **_kw: 'native')
    task = {'goal': 'Inspect the visual fixture', 'agent_profile': 'reviewer'}
    try:
        parent.prefill_messages = [{'role': 'assistant', 'content': 'p' * 35_000}]
        plain = json.loads(delegate_task(tasks=[task], parent_agent=parent))
        assert 'context window' in plain.get('error', ''), plain
        parent.prefill_messages = []
        images = ['https://fixture.invalid/one.png', 'https://fixture.invalid/two.png']
        visual = json.loads(delegate_task(tasks=[{**task, 'images': images}], parent_agent=parent))
        assert 'context window' in visual.get('error', ''), visual
        assert not sends and not list(tmp_path.rglob('manifest.json'))
    finally:
        parent.close()


def test_named_spawn_refuses_unknown_default_context_window(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    roles = tmp_path / 'agents'
    roles.mkdir()
    (roles / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviewer\n---\n' + ROLE, encoding="utf-8")
    parent = AIAgent(session_id='unverified-parent', api_key='test-key', base_url='http://127.0.0.1:1/v1',
                     provider='custom', api_mode='chat_completions', model='unknown-window-fixture',
                     platform='cli', quiet_mode=True, skip_context_files=True, skip_memory=True,
                     enabled_toolsets=['file'], save_trajectories=False)
    sends = []
    monkeypatch.setattr(AIAgent, 'run_conversation', lambda *_a, **_kw: sends.append(True))
    try:
        response = json.loads(delegate_task(tasks=[{'goal': 'Inspect the fixture', 'agent_profile': 'reviewer'}],
                                            parent_agent=parent))
        assert 'Cannot verify' in response.get('error', ''), response
        assert not sends and not list(tmp_path.rglob('manifest.json'))
    finally:
        parent.close()
