"""The profile's passive mailbox, serialized with session archive and deletion."""

from contextlib import contextmanager
from time import time
from uuid import uuid4

from persistence.conversation.mailbox import SessionMail
from persistence.core.errors import AuthorityRefusal

from .._backend import SQLiteStore, register_repository
from ..authority._runtime import refused
from ._store.compression import compression_root_on
from ._store.local import POLICY_PREFIX

_FIELDS = 'id, sender, recipient, request_id, sender_title, text, kind, reply_to, sent_at'


def local_mail_principal(conn, session_id):
    """The principal of a durable local reservation still on its own route, not a row label."""
    row = conn.execute('''SELECT json_extract(m.value, '$.principal_id')
        FROM state_meta m JOIN sessions s ON s.id=?
        WHERE m.key=? AND json_valid(m.value)
            AND json_extract(m.value, '$.session_id')=s.id
            AND json_extract(m.value, '$.route')=s.session_key''',
        (session_id, POLICY_PREFIX + session_id)).fetchone()
    return row[0] if row and isinstance(row[0], str) and row[0] else None


def worker_parent_on(conn, worker_id):
    row = conn.execute('SELECT parent FROM interactive_worker_links WHERE worker=?', (worker_id,)).fetchone()
    return row[0] if row else None


def _participant(holder, conn, sid):
    root = compression_root_on(holder, conn, sid)
    return conn.execute('SELECT id, title, archived FROM sessions WHERE id=?', (root,)).fetchone()


def _linked_participants(holder, conn, sender, recipient):
    source = _participant(holder, conn, sender)
    target = _participant(holder, conn, recipient)
    if not source or not target or source['id'] == target['id']:
        raise AuthorityRefusal('mailbox_not_linked')
    a, b = source['id'], target['id']
    if ((worker_parent_on(conn, a) != b and worker_parent_on(conn, b) != a)
            or not local_mail_principal(conn, a) or not local_mail_principal(conn, b)):
        raise AuthorityRefusal('mailbox_not_linked')
    return source, target


def _deliver(holder, conn, sender, recipient, request_id, text, kind, reply_to):
    source, target = _linked_participants(holder, conn, sender, recipient)
    sender, recipient = source['id'], target['id']
    prior = conn.execute(f'SELECT {_FIELDS} FROM session_mail WHERE sender=? AND request_id=?',
                         (sender, request_id)).fetchone()
    if prior is not None:
        existing = SessionMail(*prior)
        if (existing.recipient, existing.text, existing.kind, existing.reply_to) != (recipient, text, kind, reply_to):
            raise AuthorityRefusal('mailbox_request_conflict')
        return existing
    if source['archived'] or target['archived']:
        raise AuthorityRefusal('mailbox_session_archived')
    if reply_to is not None and conn.execute(
        'SELECT 1 FROM session_mail WHERE id=? AND sender=? AND recipient=?', (reply_to, recipient, sender)
    ).fetchone() is None:
        raise AuthorityRefusal('mailbox_invalid_reply')
    values = (uuid4().hex, sender, recipient, request_id, source['title'] or sender, text, kind, reply_to, time())
    conn.execute(f'INSERT INTO session_mail ({_FIELDS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', values)
    return SessionMail(*values)


@contextmanager
def _snapshot(holder):
    with holder._read_ctx() as conn:
        began = not conn.in_transaction
        if began:
            conn.execute('BEGIN')
        try:
            yield conn
        finally:
            if began and conn.in_transaction:
                conn.rollback()


class SQLiteMailboxRepository:
    def __init__(self, store: SQLiteStore):
        self._store = store

    def root(self, session_id: str) -> str:
        holder = self._store.holder()
        with refused(holder, session_id), _snapshot(holder) as conn:
            return compression_root_on(holder, conn, session_id)

    def worker_parent(self, worker_id: str) -> str | None:
        holder = self._store.holder()
        with refused(holder, worker_id), holder._read_ctx() as conn:
            return worker_parent_on(conn, worker_id)

    def has_active_link(self, session_id: str) -> bool:
        """Discover either end of a durable link, not display-only orchestrator attribution."""
        holder = self._store.holder()
        with refused(holder, session_id), _snapshot(holder) as conn:
            source = _participant(holder, conn, session_id)
            if source is None or source['archived']:
                return False
            root = source['id']
            peers = conn.execute('''SELECT s.id FROM sessions s JOIN (
                SELECT parent AS id FROM interactive_worker_links WHERE worker=?
                UNION ALL SELECT worker FROM interactive_worker_links WHERE parent=?
            ) peer ON peer.id=s.id WHERE s.archived=0''', (root, root))
            return bool(local_mail_principal(conn, root) and
                        any(local_mail_principal(conn, peer[0]) for peer in peers))

    def send(self, sender: str, recipient: str, request_id: str, text: str, *,
             kind: str | None = None, reply_to: str | None = None) -> SessionMail:
        """Authorization, archive, retry and the insert all see the same write snapshot."""
        if kind is None:
            kind = 'reply' if reply_to is not None else 'report'
        if (kind not in ('report', 'question', 'reply') or ((kind == 'reply') != (reply_to is not None))
                or not all(isinstance(v, str) and v.strip() for v in (sender, recipient, request_id, text))
                or len(request_id) > 128 or len(text) > 4000
                or (reply_to is not None and not isinstance(reply_to, str))):
            raise AuthorityRefusal('invalid_params')
        holder = self._store.holder()
        with refused(holder, sender):
            return holder._execute_write(
                lambda conn: _deliver(holder, conn, sender, recipient, request_id, text, kind, reply_to))

    def inbox(self, recipient: str, *, after: str | None = None, limit: int = 6,
              expected_root: str | None = None) -> tuple[SessionMail, ...]:
        if (not isinstance(recipient, str) or not recipient.strip() or type(limit) is not int
                or not 1 <= limit <= 6 or (after is not None and not isinstance(after, str))):
            raise AuthorityRefusal('invalid_params')
        holder = self._store.holder()
        with refused(holder, recipient), _snapshot(holder) as conn:
            target = _participant(holder, conn, recipient)
            if target is None or (expected_root is not None and target['id'] != expected_root):
                raise AuthorityRefusal('not_found')
            recipient = target['id']
            if not local_mail_principal(conn, recipient):
                # A transferred or ordinary nonlocal session cannot read mail. Keep the empty
                # inbox behavior for unlinked chats, without accepting any foreign cursor.
                if after is not None:
                    raise AuthorityRefusal('mailbox_invalid_cursor')
                return ()
            sequence = 0
            if after is not None:
                cursor = conn.execute('SELECT sequence FROM session_mail WHERE recipient=? AND id=?',
                                      (recipient, after)).fetchone()
                if cursor is None:
                    raise AuthorityRefusal('mailbox_invalid_cursor')
                sequence = cursor[0]
            return tuple(SessionMail(*row) for row in conn.execute(
                f'SELECT {_FIELDS} FROM session_mail WHERE recipient=? AND sequence>? ORDER BY sequence LIMIT ?',
                (recipient, sequence, limit)))


register_repository('mailbox', SQLiteMailboxRepository)
