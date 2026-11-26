"""A native linked chat starts on its first brief; subsequent mailbox traffic is passive."""

import asyncio
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading

from model_tools import handle_function_call
from persistence_assembly import open_persistence_reader
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until


class _RecordingServer(ThreadingHTTPServer):
    requests: list[dict]


async def _result(ws, method, **params):
    reply = await rpc(ws, method, **params)
    assert 'result' in reply, reply
    return reply['result']


def _send(sender, **args):
    result = json.loads(handle_function_call('session_mailbox', {'action': 'send', **args}, session_id=sender))
    assert 'message' in result, result
    return result['message']


def _admissions(home, sid):
    with open_persistence_reader(home / 'state.db') as reader:
        return reader.admissions.list(session_id=sid, pending_only=False)


async def _handoff(ws, home, work, peer):
    project = (await _result(ws, 'projects.create', name='Handoff project', folders=[str(work)]))['project']
    main = (await _result(ws, 'session.create', source='gui', request_id='main', title='Main',
                          cwd=str(work), model='handoff-model', provider='custom', toolsets=[]))['session_id']
    main_info = await _result(ws, 'session.info', session_id=main)
    launch = dict(session_id=main, request_id='create-worker', title='Handoff worker')
    worker = (await _result(ws, 'session.create_worker', **launch))['session_id']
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
    assert not _admissions(home, worker)
    assert peer.requests == []

    brief = 'Review EXAMPLE-42. Draft only; do not publish.'
    submit = dict(session_id=worker, input_id='first-brief', text=brief)
    admitted = await _result(ws, 'prompt.submit', **submit)
    assert admitted['ref']['session_id'] == worker
    retry = await _result(ws, 'prompt.submit', **submit)
    assert retry['admission_id'] == admitted['admission_id']

    async def settled():
        receipt = await _result(ws, 'prompt.receipt', session_id=worker, admission_id=admitted['admission_id'])
        return receipt['status'] == 'terminal'

    await async_wait_until(settled, timeout=30, what='the worker brief to settle')
    retry = await _result(ws, 'prompt.submit', **submit)
    assert (retry['admission_id'], retry['status']) == (admitted['admission_id'], 'terminal')
    before = {sid: (await _result(ws, 'session.resume', session_id=sid))['messages'] for sid in (main, worker)}
    assert before[main] == []
    assert [(row['role'], row['content']) for row in before[worker]] == [
        ('user', brief), ('assistant', 'RECOVERY_ACK_' + brief),
    ]

    report = _send(worker, recipient=main, request_id='report', kind='report', text='Draft is ready.')
    question = _send(worker, recipient=main, request_id='question', kind='question', text='Which branch?')
    answer = _send(main, recipient=worker, request_id='reply', reply_to=question['id'], text='Use trunk.')
    for item, sender, recipient, title, kind, reply_to, text in (
        (report, worker, main, launch['title'], 'report', None, 'Draft is ready.'),
        (question, worker, main, launch['title'], 'question', None, 'Which branch?'),
        (answer, main, worker, 'Main', 'reply', question['id'], 'Use trunk.'),
    ):
        fields = ('sender', 'recipient', 'sender_title', 'kind', 'reply_to', 'text')
        assert tuple(item[field] for field in fields) == (sender, recipient, title, kind, reply_to, text)
    for sid, expected in ((main, [report, question]), (worker, [answer])):
        assert (await _result(ws, 'session.mailbox.inbox', session_id=sid))['messages'] == expected
        assert (await _result(ws, 'session.resume', session_id=sid))['messages'] == before[sid]

    assert not _admissions(home, main)
    assert [(row.admission_id, row.target_session_id, row.status) for row in _admissions(home, worker)] == [
        (admitted['admission_id'], worker, 'terminal'),
    ]
    assert [request['model'] for request in peer.requests] == ['handoff-model']
    assert [msg['content'] for msg in peer.requests[0]['messages'] if msg['role'] == 'user'] == [brief]


def test_worker_brief_starts_once_and_linked_mail_stays_out_of_both_transcripts(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    home, user, work = (tmp_path / name for name in ('state', 'user', 'work'))
    for path in (home, user, work):
        path.mkdir(mode=0o700)
    monkeypatch.setattr(Path, 'home', lambda: user)
    monkeypatch.setenv('HERMES_HOME', str(home))
    with _RecordingServer(('127.0.0.1', 0), Model) as peer:
        peer.requests = []
        thread = threading.Thread(target=peer.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{peer.server_port}/v1'
            (home / 'config.yaml').write_text(json.dumps({
                'gateway': {'multiplex_profiles': False},
                'model': {'provider': 'custom', 'default': 'different-profile-default', 'base_url': url},
                'auxiliary': {'title_generation': {'enabled': False}},
                'platform_toolsets': {'cli': []},
            }), encoding='utf-8')
            env = dict(child_env(), HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
                       PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url,
                       PYTHONUNBUFFERED='1')

            async def run(descriptor):
                async with websocket(home, descriptor) as ws:
                    await _handoff(ws, home, work, peer)

            with daemon(root, home, env, barrier=False) as (_, descriptor):
                asyncio.run(run(descriptor))
        finally:
            peer.shutdown()
            thread.join(timeout=5)
