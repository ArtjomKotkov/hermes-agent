"""A native linked chat starts on its first brief; subsequent mailbox traffic is passive."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import cast

from persistence_assembly import open_persistence_reader
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until


class _RecordingServer(ThreadingHTTPServer):
    requests: list[dict]
    actions: dict[str, dict]


class _MailModel(BaseHTTPRequestHandler):
    """Script inference only; the gateway must advertise and execute the real tool."""

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not body.get('messages'):
            self.send_error(404)
            return
        peer = cast(_RecordingServer, self.server)
        peer.requests.append(body)
        messages = body['messages']
        prompt = next(m['content'] for m in reversed(messages) if m['role'] == 'user')
        args = peer.actions.get(prompt)
        message = {'role': 'assistant', 'content': 'ACK_' + prompt}
        if args and messages[-1]['role'] != 'tool':
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'call_' + args['request_id'], 'type': 'function',
                'function': {'name': 'session_mailbox', 'arguments': json.dumps(args)},
            }]}
        choice = {'index': 0, 'finish_reason': 'tool_calls' if 'tool_calls' in message else 'stop'}
        if body.get('stream'):
            content_type = 'text/event-stream'
            payload = ('data: ' + json.dumps({'id': 'mail', 'choices': [{**choice, 'delta': message}]})
                       + '\n\ndata: [DONE]\n').encode()
        else:
            content_type = 'application/json'
            payload = json.dumps({'id': 'mail', 'choices': [{**choice, 'message': message}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


async def _result(ws, method, **params):
    reply = await rpc(ws, method, **params)
    assert 'result' in reply, reply
    return reply['result']


async def _has_mailbox(ws, sid):
    catalog = await _result(ws, 'tools.show', session_id=sid)
    return any(tool['name'] == 'session_mailbox' for section in catalog['sections'] for tool in section['tools'])


def _admissions(home, sid):
    with open_persistence_reader(home / 'state.db') as reader:
        return reader.admissions.list(session_id=sid, pending_only=False)


async def _turn(ws, sid, input_id, text):
    submit = dict(session_id=sid, input_id=input_id, text=text)
    admission = await _result(ws, 'prompt.submit', **submit)
    assert admission['ref']['session_id'] == sid
    assert (await _result(ws, 'prompt.submit', **submit))['admission_id'] == admission['admission_id']

    async def settled():
        receipt = await _result(ws, 'prompt.receipt', session_id=sid, admission_id=admission['admission_id'])
        return receipt['status'] == 'terminal'

    await async_wait_until(settled, timeout=30, what=f'{input_id} to settle')
    retry = await _result(ws, 'prompt.submit', **submit)
    assert (retry['admission_id'], retry['status']) == (admission['admission_id'], 'terminal')
    return admission['admission_id']


async def _inbox(ws, sid):
    return (await _result(ws, 'session.mailbox.inbox', session_id=sid))['messages']


def _mail_request(peer, prompt, delivered):
    calls = [r for r in peer.requests if any(m['role'] == 'user' and m['content'] == prompt for m in r['messages'])]
    initial, follow_up = calls
    assert initial['model'] == 'handoff-model'
    assert 'session_mailbox' in {tool['function']['name'] for tool in initial['tools']}
    assert json.loads(follow_up['messages'][-1]['content'])['message']['id'] == delivered['id']


async def _handoff(ws, home, work, peer):
    project = (await _result(ws, 'projects.create', name='Handoff project', folders=[str(work)]))['project']
    main = (await _result(ws, 'session.create', source='gui', request_id='main', title='Main',
                          cwd=str(work), model='handoff-model', provider='custom', follow_profile_config=True))['session_id']
    main_info = await _result(ws, 'session.info', session_id=main)
    assert not await _has_mailbox(ws, main)
    warm_main = await _turn(ws, main, 'warm-main', 'Prepare for a worker')
    assert not await _has_mailbox(ws, main)
    launch = dict(session_id=main, request_id='create-worker', title='Handoff worker')
    created = await _result(ws, 'session.create_worker', **launch)
    worker = created['session_id']
    assert worker != main
    assert (await _result(ws, 'session.create_worker', **launch))['session_id'] == worker
    info = await _result(ws, 'session.info', session_id=worker)
    assert info['launch_request']['orchestrator_session_id'] == main
    assert info['title'] == launch['title']
    for route in (main_info, info):
        assert (route['project']['id'], route['cwd'], route['model'], route['provider'], route['archived']) == (
            project['id'], str(work), 'handoff-model', 'custom', False,
        )
    empty = await _result(ws, 'session.resume', session_id=worker)
    assert empty['stored_session_id'] == worker
    assert empty['messages'] == []
    assert await _has_mailbox(ws, worker), 'worker lost mailbox after resume'
    assert 'session_mailbox' in created['info']['tools']
    assert 'session_mailbox' in empty['info']['tools']
    assert await _has_mailbox(ws, main), 'already-open Main did not acquire mailbox after linking'
    foreign = await rpc(ws, 'tools.show', session_id=worker, profile='unrelated-profile')
    assert foreign['error']['data']['reason'] == 'profile_mismatch', foreign
    assert not _admissions(home, worker)
    assert len(peer.requests) == 1

    standalone = (await _result(ws, 'session.create', source='gui', request_id='display-only',
                                orchestrator_session_id=main, cwd=str(work)))['session_id']
    assert not await _has_mailbox(ws, standalone)
    main_before = await _result(ws, 'session.resume', session_id=main)
    assert 'session_mailbox' in main_before['info']['tools']  # Main's agent predates the link.
    with open_persistence_reader(home / 'state.db') as reader:
        for sid in (main, worker):
            policy = reader.bindings.receipt(sid).policy
            assert 'session_mailbox' not in policy['toolsets']
            assert 'toolsets' not in json.loads(policy['request_json'])

    brief = 'Review EXAMPLE-42. Draft only; do not publish.'
    peer.actions[brief] = dict(action='send', recipient=main, request_id='question', kind='question', text='Which branch?')
    worker_turn = await _turn(ws, worker, 'first-brief', brief)
    question, = await _inbox(ws, main)
    assert (question['sender'], question['recipient'], question['sender_title'], question['kind'], question['text']) == (
        worker, main, launch['title'], 'question', 'Which branch?',
    )
    _mail_request(peer, brief, question)
    assert [row.admission_id for row in _admissions(home, main)] == [warm_main]
    assert (await _result(ws, 'session.resume', session_id=main))['messages'] == main_before['messages']
    worker_history = (await _result(ws, 'session.resume', session_id=worker))['messages']
    assert [row['content'] for row in worker_history if row['role'] == 'user'] == [brief]
    return main, worker, standalone, question, worker_history, worker_turn


async def _cold_reply(ws, home, peer, handoff):
    main, worker, standalone, question, worker_history, worker_turn = handoff
    for sid in (main, worker):
        reopened = await _result(ws, 'session.resume', session_id=sid)
        assert 'session_mailbox' in reopened['info']['tools']
        assert await _has_mailbox(ws, sid)
    await _result(ws, 'session.resume', session_id=standalone)
    assert not await _has_mailbox(ws, standalone)

    prompt = 'Reply to the worker.'
    peer.actions[prompt] = dict(action='send', recipient=worker, request_id='reply',
                                reply_to=question['id'], text='Use trunk.')
    await _turn(ws, main, 'answer-worker', prompt)
    answer, = await _inbox(ws, worker)
    assert (answer['sender'], answer['recipient'], answer['kind'], answer['reply_to'], answer['text']) == (
        main, worker, 'reply', question['id'], 'Use trunk.',
    )
    _mail_request(peer, prompt, answer)
    assert [row.admission_id for row in _admissions(home, worker)] == [worker_turn]
    assert (await _result(ws, 'session.resume', session_id=worker))['messages'] == worker_history

    worker_info = await _result(ws, 'session.resume', session_id=worker)
    await _result(ws, 'session.mutate', session_id=worker, request_id='archive-worker',
                  expected_revision=worker_info['revision'], operation='archive', payload={'archived': True})
    assert not await _has_mailbox(ws, worker)
    assert not await _has_mailbox(ws, main)  # Main still has a cached agent built with mailbox.


def test_linked_mail_tool_survives_restart_without_starting_recipient_turns(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    home, user, work = (tmp_path / name for name in ('state', 'user', 'work'))
    for path in (home, user, work):
        path.mkdir(mode=0o700)
    monkeypatch.setattr(Path, 'home', lambda: user)
    monkeypatch.setenv('HERMES_HOME', str(home))
    with _RecordingServer(('127.0.0.1', 0), _MailModel) as peer:
        peer.requests = []
        peer.actions = {}
        thread = threading.Thread(target=peer.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{peer.server_port}/v1'
            config = json.dumps({
                'gateway': {'multiplex_profiles': False},
                'model': {'provider': 'custom', 'default': 'different-profile-default', 'base_url': url},
                'auxiliary': {'title_generation': {'enabled': False}},
                'platform_toolsets': {'cli': []},
            })
            (home / 'config.yaml').write_text(config, encoding='utf-8')
            env = dict(child_env(), HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
                       PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url,
                       PYTHONUNBUFFERED='1')

            async def run(descriptor):
                async with websocket(home, descriptor) as ws:
                    return await _handoff(ws, home, work, peer)

            async def reopen(descriptor, handoff):
                async with websocket(home, descriptor) as ws:
                    await _cold_reply(ws, home, peer, handoff)

            with daemon(root, home, env, barrier=False) as (_, descriptor):
                handoff = asyncio.run(run(descriptor))
            with daemon(root, home, env, barrier=False) as (_, descriptor):
                asyncio.run(reopen(descriptor, handoff))
            assert (home / 'config.yaml').read_text(encoding='utf-8') == config
        finally:
            peer.shutdown()
            thread.join(timeout=5)
