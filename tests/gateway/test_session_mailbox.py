from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3
from threading import Event
from types import SimpleNamespace

import pytest
import pytest_asyncio

from persistence.conversation.sessions import NewSession
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope


def test_display_attribution_does_not_grant_mail(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession(session_id=SessionId('main'), source='gui'))
        store.sessions.create(NewSession(session_id=SessionId('display-only'), source='gui',
                                         model_config={'_orchestrator_from': 'main'}))
        with pytest.raises(AuthorityRefusal, match='mailbox_not_linked'):
            store.mailbox.send('display-only', 'main', 'report', 'Not a bound worker')


@pytest.mark.asyncio
@pytest.mark.parametrize('method, params', [
    ('session.mailbox.inbox', {}),
    ('session.create_worker', {'title': 'Worker', 'request_id': 'worker'}),
])
@pytest.mark.parametrize('invalid_id', [None, 42, [], {}])
async def test_mailbox_methods_refuse_non_string_session_id(tmp_path, monkeypatch, method, params, invalid_id):
    from tests.gateway.test_session_presence import _Client, _connect

    conn = await _connect(tmp_path, monkeypatch)
    client = _Client(conn)
    try:
        reply = await client.call(method, session_id=invalid_id, **params)
        assert reply and reply['error']['data']['reason'] == 'invalid_params', reply
        assert reply['error']['data']['field'] == 'session_id'
    finally:
        await client.connection.close()
        await conn.connection.close()


@pytest_asyncio.fixture
async def linked(tmp_path, monkeypatch):
    from tests.gateway.test_session_presence import _Client, _connect

    conn = await _connect(tmp_path, monkeypatch)
    client = _Client(conn)
    store = conn.authority.persistence

    async def chat(name):
        result = await client.call('session.create', source='gui', request_id=name,
                                   model='m', provider='custom', base_url='https://model.invalid/v1',
                                   cwd=str(store.scope.profile_dir))
        assert result and 'result' in result, result
        return SessionId(result['result']['session_id'])

    async def worker(parent, name):
        result = await client.call('session.create_worker', session_id=parent, title=name.upper(), request_id=name)
        assert result and 'result' in result, result
        return SessionId(result['result']['session_id'])

    try:
        main = await chat('main')
        yield SimpleNamespace(home=store.scope.profile_dir, store=store, client=client, main=main,
                              worker=await worker(main, 'worker'), sibling=await worker(main, 'sibling'),
                              unrelated=await chat('unrelated'))
    finally:
        await client.connection.close()
        await conn.connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid_profile', [42, [], {}, '', '   '])
async def test_malformed_profile_never_reads_or_creates_in_default(linked, invalid_profile):
    linked.store.mailbox.send(linked.worker, linked.main, 'private', 'Do not return on an invalid route')
    for method, params in (
        ('session.mailbox.inbox', {}),
        ('session.create_worker', {'title': 'Should not exist', 'request_id': 'invalid-profile'}),
    ):
        reply = await linked.client.call(method, session_id=linked.main, profile=invalid_profile, **params)
        assert reply and reply.get('error', {}).get('data', {}).get('reason') == 'invalid_params', reply
        assert reply['error']['data']['field'] == 'profile'
    rows = await linked.client.call('session.list', title='Should not exist')
    assert rows and rows['result']['sessions'] == []


def test_bidirectional_replies_are_durable_and_not_user_prompts(linked):
    box = linked.store.mailbox
    first = box.send(linked.worker, linked.main, 'one', 'First question?', kind='question')
    second = box.send(linked.worker, linked.main, 'two', 'Second question?', kind='question')
    reply_two = box.send(linked.main, linked.worker, 'three', 'Second answer', reply_to=second.id)
    reply_one = box.send(linked.main, linked.worker, 'four', 'First answer', reply_to=first.id)

    with open_persistence_reader(linked.home / 'state.db') as reader:
        assert reader.mailbox.inbox(linked.main) == (first, second)
        assert reader.mailbox.inbox(linked.worker) == (reply_two, reply_one)
    assert (reply_two.reply_to, reply_one.reply_to) == (second.id, first.id)
    assert first.sender_title == 'WORKER'
    with open_persistence(profile_scope(home=linked.home)) as store:
        assert store.sessions.get(linked.main).message_count == 0
        assert store.sessions.get(linked.worker).message_count == 0


def test_concurrent_exact_retry_does_not_duplicate_and_changed_text_is_refused(linked):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = tuple(pool.map(lambda _: linked.store.mailbox.send(linked.worker, linked.main, 'same', 'Report'), range(8)))
    box = linked.store.mailbox
    assert all(item == results[0] for item in results)
    assert box.inbox(linked.main) == (results[0],)
    with pytest.raises(AuthorityRefusal, match='mailbox_request_conflict'):
        box.send(linked.worker, linked.main, 'same', 'Changed')


def test_unlinked_targets_and_cross_thread_replies_are_refused(linked):
    box = linked.store.mailbox
    question = box.send(linked.worker, linked.main, 'one', 'Question?', kind='question')
    for sender, target in ((linked.worker, linked.sibling), (linked.worker, linked.unrelated), (linked.main, linked.main)):
        with pytest.raises(AuthorityRefusal, match='mailbox_not_linked'):
            box.send(sender, target, 'bad-target', 'Do not deliver')
    with pytest.raises(AuthorityRefusal, match='mailbox_invalid_reply'):
        box.send(linked.main, linked.sibling, 'bad-reply', 'Wrong thread', reply_to=question.id)
    assert box.inbox(linked.sibling) == ()
    with pytest.raises(AuthorityRefusal, match='mailbox_invalid_cursor'):
        box.inbox(linked.sibling, after=question.id)


@pytest.mark.asyncio
async def test_archive_rejects_new_delivery_without_losing_old_mail(linked):
    box = linked.store.mailbox
    report = box.send(linked.main, linked.worker, 'one', 'Before archive')
    with open_persistence(profile_scope(home=linked.home)) as store:
        store.sessions.set_archived(linked.worker, True)
    with pytest.raises(AuthorityRefusal, match='mailbox_session_archived'):
        box.send(linked.main, linked.worker, 'two', 'After archive')
    assert box.inbox(linked.worker) == (report,)
    reply = await linked.client.call('session.mailbox.inbox', session_id=linked.worker)
    assert reply and reply['result']['messages'][0]['id'] == report.id
    assert box.send(linked.main, linked.worker, 'one', 'Before archive') == report


def test_delete_removes_both_mail_directions_from_surviving_inbox(linked):
    box = linked.store.mailbox
    question = box.send(linked.worker, linked.main, 'first', 'Question?', kind='question')
    box.send(linked.main, linked.worker, 'answer', 'Answer', reply_to=question.id)
    remaining = box.send(linked.sibling, linked.main, 'first', 'Keep this report')
    with open_persistence(profile_scope(home=linked.home)) as store:
        assert store.sessions.delete(linked.worker, media_root=str(linked.home)) == (linked.worker,)
    assert box.inbox(linked.main) == (remaining,)
    with pytest.raises(AuthorityRefusal, match='mailbox_invalid_cursor'):
        box.inbox(linked.main, after=question.id)
    with pytest.raises(AuthorityRefusal, match='mailbox_not_linked'):
        box.send(linked.main, linked.worker, 'later', 'After delete')


@pytest.mark.parametrize('mutation, refusal', [('archive', 'mailbox_session_archived'), ('delete', 'mailbox_not_linked')])
def test_delivery_waiting_on_session_writer_is_refused(linked, mutation, refusal):
    box = linked.store.mailbox
    active = Event()

    def send():
        active.set()
        return box.send(linked.worker, linked.main, 'racing', 'No delivery after lifecycle change')

    with ThreadPoolExecutor(max_workers=1) as pool, closing(sqlite3.connect(linked.home / 'state.db')) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        conn.execute('BEGIN IMMEDIATE')
        if mutation == 'archive':
            conn.execute('UPDATE sessions SET archived=1 WHERE id=?', (linked.worker,))
        else:
            conn.execute('DELETE FROM sessions WHERE id=?', (linked.worker,))
        pending = pool.submit(send)
        try:
            assert active.wait(5)
            with pytest.raises(TimeoutError):
                pending.result(timeout=2)
        finally:
            conn.commit()
        with pytest.raises(AuthorityRefusal, match=refusal):
            pending.result(timeout=10)
    assert box.inbox(linked.main) == ()


@pytest.mark.asyncio
async def test_gateway_refuses_mail_read_without_capability_or_session_ownership(linked):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_session_presence import _peer

    linked.store.mailbox.send(linked.worker, linked.main, 'read-guard', 'Private mail')
    owner = linked.client.connection

    async def connect_and_read(overrides):
        identity = {**owner._identity, **overrides}
        peer = AuthorityConnection(owner.authority, _peer(identity), identity)
        try:
            return await peer.dispatch({'id': 1, 'method': 'session.mailbox.inbox',
                                        'params': {'session_id': linked.main}})
        finally:
            await peer.close()

    for identity in ({'capabilities': ['session:create']}, {'user_id': 'uid:2'}):
        reply = await connect_and_read(identity)
        assert reply and reply['error']['data']['reason'] == 'permission_denied', reply

    missing = await linked.client.call('session.mailbox.inbox', session_id='absent')
    assert missing and missing['error']['data']['reason'] == 'not_found', missing


@pytest.mark.asyncio
async def test_owned_display_link_is_not_a_worker_grant(linked):
    result = await linked.client.call('session.create', source='gui', request_id='display',
                                      orchestrator_session_id=linked.main)
    assert result and 'result' in result, result
    sid = SessionId(result['result']['session_id'])
    row = linked.store.sessions.get(sid)
    assert row and row.orchestrator_from == linked.main
    with pytest.raises(AuthorityRefusal, match='mailbox_not_linked'):
        linked.store.mailbox.send(linked.main, sid, 'display-only', 'Not a bound worker')


@pytest.mark.asyncio
async def test_linked_mailbox_catalog_respects_viewer_authority(linked):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_session_presence import _peer

    owner = linked.client.connection
    for overrides, allowed in (({'capabilities': ['session:read']}, True), ({'user_id': 'uid:2'}, False)):
        identity = {**owner._identity, **overrides}
        peer = AuthorityConnection(owner.authority, _peer(identity), identity, operator=allowed)
        try:
            catalog = await peer.dispatch({'id': 1, 'method': 'tools.show', 'params': {'session_id': linked.main}})
            if allowed:
                assert catalog and 'result' in catalog, catalog
                assert all(tool['name'] != 'session_mailbox' for section in catalog['result']['sections']
                           for tool in section['tools'])
                info = await peer.dispatch({'id': 2, 'method': 'session.resume', 'params': {'session_id': linked.main}})
                assert info and 'session_mailbox' not in info['result']['info']['tools'], info
            else:
                assert catalog and catalog['error']['data']['reason'] == 'permission_denied', catalog
        finally:
            await peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('toolsets, visible', [([], False), (['session_mailbox'], True)])
async def test_explicit_toolset_pick_still_controls_linked_parent(linked, toolsets, visible):
    created = await linked.client.call('session.create', source='gui', request_id='picked-main',
                                       model='m', provider='custom', base_url='https://model.invalid/v1',
                                       cwd=str(linked.home), toolsets=toolsets)
    assert created and 'result' in created, created
    main = created['result']['session_id']
    worker = await linked.client.call('session.create_worker', session_id=main, title='Picked worker',
                                      request_id='picked-worker')
    assert worker and 'result' in worker, worker
    info = await linked.client.call('session.resume', session_id=main)
    assert info and ('session_mailbox' in info['result']['info']['tools']) == visible, info


@pytest.mark.asyncio
async def test_visible_parent_must_belong_to_the_creating_principal(linked):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_session_presence import _peer

    owner = linked.client.connection
    identity = {**owner._identity, 'user_id': 'uid:2'}
    peer = AuthorityConnection(owner.authority, _peer(identity), identity, operator=True)
    try:
        # Even a transport with operator read access does not mint a worker under another owner.
        visible = await peer.dispatch({'id': 1, 'method': 'session.info',
                                       'params': {'session_id': linked.main}})
        assert visible and 'result' in visible, visible
        result = await peer.dispatch({'id': 2, 'method': 'session.create_worker',
                                      'params': {'session_id': linked.main,
                                                 'request_id': 'other-owner', 'title': 'Other owner'}})
        assert result and result['error']['data']['reason'] == 'permission_denied', result
    finally:
        await peer.close()


def test_agents_exchange_mail_via_tool_dispatch_without_a_user_prompt(linked, monkeypatch):
    from model_tools import get_tool_definitions, handle_function_call

    monkeypatch.setenv('HERMES_HOME', str(linked.home))
    definitions = get_tool_definitions(enabled_toolsets=['session_mailbox'], skip_tool_search_assembly=True)
    assert 'session_mailbox' in {item['function']['name'] for item in definitions}

    def call(session, **args):
        return json.loads(handle_function_call('session_mailbox', args, session_id=session))

    question = call(linked.worker, action='send', recipient=linked.main, request_id='q',
                    text='Which branch?', kind='question')['message']
    assert call(linked.main, action='inbox')['messages'] == [question]
    answer = call(linked.main, action='send', recipient=linked.worker, request_id='a',
                  text='Use main.', reply_to=question['id'])['message']
    assert call(linked.worker, action='inbox')['messages'] == [answer]
    assert call(None, action='inbox')['error'] == 'mailbox_session_required'
    assert call(linked.worker, action='send', recipient=linked.unrelated, request_id='bad',
                text='No')['error'] == 'mailbox_not_linked'
    with open_persistence(profile_scope(home=linked.home)) as store:
        assert store.sessions.get(linked.main).message_count == 0


def test_tool_inbox_paginates_in_delivery_order(linked, monkeypatch):
    from model_tools import handle_function_call

    monkeypatch.setenv('HERMES_HOME', str(linked.home))
    box = linked.store.mailbox
    first = box.send(linked.worker, linked.main, 'one', 'First')
    second = box.send(linked.worker, linked.main, 'two', 'Second')
    first_page = json.loads(handle_function_call('session_mailbox', {'action': 'inbox', 'limit': 1}, session_id=linked.main))
    last_page = json.loads(handle_function_call('session_mailbox', {
        'action': 'inbox', 'limit': 1, 'after': first_page['next_cursor'],
    }, session_id=linked.main))
    assert [item['id'] for item in first_page['messages']] == [first.id]
    assert [item['id'] for item in last_page['messages']] == [second.id]
    assert last_page['has_more'] is False


def test_mailbox_identity_survives_compression(linked):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    box = linked.store.mailbox
    question = box.send(linked.worker, linked.main, 'q', 'Question?', kind='question')
    with open_persistence(profile_scope(home=linked.home)) as store:
        for sid, tip in ((linked.main, 'main-tip'), (linked.worker, 'worker-tip')):
            store.lineage.publish_compression_child(sid, CompressionChild(SessionId(tip), 'gui'),
                [NewMessage(role='assistant', content='Handoff')], require_compression_lease=False)
    assert box.inbox('main-tip') == (question,)
    answer = box.send('main-tip', 'worker-tip', 'a', 'Answer', reply_to=question.id)
    assert box.inbox(linked.worker) == (answer,)
    assert box.send(linked.main, linked.worker, 'a', 'Answer', reply_to=question.id) == answer
    assert box.inbox(linked.unrelated) == ()


@pytest.mark.asyncio
async def test_gateway_exposes_worker_mail_without_settling_open_clarify(tmp_path, monkeypatch):
    import asyncio

    from gateway.session_server_requests import ask_viewer_result, open_requests
    from model_tools import handle_function_call
    from tests.gateway.test_session_presence import _Client, _attach, _connect, async_wait_until

    conn = await _connect(tmp_path, monkeypatch)
    client = _Client(conn)
    asking = None
    try:
        created = await client.call('session.create', source='gui', request_id='main',
                                    model='m', provider='custom', base_url='https://model.invalid/v1',
                                    cwd=str(conn.authority.persistence.scope.profile_dir))
        assert created and 'result' in created, created
        main = created['result']['session_id']
        await _attach(client, main)
        created = await client.call('session.create_worker', session_id=main, title='Mail worker',
                                    request_id='create-mail-worker')
        assert created and 'result' in created, created
        worker = created['result']['session_id']
        events = conn.authority.sessions[main].event_stream
        asking = asyncio.create_task(asyncio.to_thread(
            ask_viewer_result, events, main, 'clarify',
            {'questions': [{'qid': 'q', 'question': 'Proceed?'}]}, qids=['q'], timeout=10,
        ))
        opened = await async_wait_until(lambda: open_requests(events, main), timeout=5)
        result = json.loads(handle_function_call('session_mailbox', {
            'action': 'send', 'recipient': main, 'request_id': 'q', 'text': 'Worker question?', 'kind': 'question',
        }, session_id=worker))
        assert 'message' in result, result
        snapshot = await client.call('session.mailbox.inbox', session_id=main)
        assert snapshot and 'result' in snapshot, snapshot
        assert snapshot['result']['messages'][0]['id'] == result['message']['id']
        assert snapshot['result']['messages'][0]['sender_title'] == 'Mail worker'
        assert open_requests(events, main) == opened
        assert not asking.done()
        await client.connection.dispatch({'jsonrpc': '2.0', 'id': opened[0]['id'],
                                          'result': {'answers': {'q': 'yes'}}})
        answered = await asking
        assert answered and answered['answers'] == {'q': 'yes'}
    finally:
        await client.connection.close()
        await conn.connection.close()
        if asking is not None:
            await asking


@pytest.mark.asyncio
async def test_gateway_links_worker_at_parent_compression_tip(tmp_path, monkeypatch):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.gateway.test_session_presence import _Client, _connect

    conn = await _connect(tmp_path, monkeypatch)
    client = _Client(conn)
    store = conn.authority.persistence
    try:
        created = await client.call('session.create', source='gui', request_id='main',
                                    model='m', provider='custom', base_url='https://model.invalid/v1',
                                    cwd=str(store.scope.profile_dir))
        assert created and 'result' in created, created
        main = SessionId(created['result']['session_id'])
        tip = SessionId('parent-tip')
        store.lineage.publish_compression_child(main, CompressionChild(tip, 'gui'),
            [NewMessage(role='assistant', content='Handoff')], require_compression_lease=False)
        created = await client.call('session.create_worker', session_id=tip, title='Tip Worker',
                                    request_id='worker-at-tip')
        assert created and 'result' in created, created
        worker = created['result']['session_id']
        row = store.sessions.get(worker)
        assert row and row.orchestrator_from == main
        box = store.mailbox
        delivery = box.send(worker, tip, 'report', 'Still linked')
        snapshot = await client.call('session.mailbox.inbox', session_id=tip)
        assert snapshot and snapshot['result']['messages'][0]['id'] == delivery.id
        retry = await client.call('session.create_worker', session_id=main, title='Tip Worker',
                                  request_id='worker-at-tip')
        assert retry and retry['result']['session_id'] == worker
        assert box.has_active_link(main) and box.has_active_link(worker)
        store.sessions.set_archived(tip, True)
        assert not box.has_active_link(main) and not box.has_active_link(worker)
    finally:
        await client.connection.close()
        await conn.connection.close()
