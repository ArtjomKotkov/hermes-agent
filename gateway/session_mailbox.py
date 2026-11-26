"""Passive mail projection for authenticated session viewers and agent turns."""

import asyncio
from dataclasses import asdict

from gateway.session_persistence import authority_persistence
from persistence.conversation.mailbox import MailboxRepository
from persistence.core.errors import AuthorityRefusal



def linked_scope_problem(session_id, profile) -> str | None:
    if not isinstance(session_id, str) or not session_id.strip():
        return 'session_id'
    if profile is not None and (not isinstance(profile, str) or not profile.strip()):
        return 'profile'
    return None


async def linked_session_root(authority, actor, method, session_id: str) -> str:
    required = {'session:read', 'session:create'} if method == 'session.create_worker' else {'session:read'}
    if not required <= actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    return await asyncio.to_thread(authority_persistence(authority).mailbox.root, session_id)


def mailbox_page(mailbox: MailboxRepository, recipient: str, *, after: str | None = None, limit: int = 3,
                 expected_root: str | None = None) -> dict:
    if type(limit) is not int or not 1 <= limit <= 5:
        raise AuthorityRefusal('invalid_params')
    items = mailbox.inbox(recipient, after=after, limit=limit + 1, expected_root=expected_root)
    visible = items[:limit]
    return {'messages': [asdict(item) for item in visible],
            'next_cursor': visible[-1].id if visible else after,
            'has_more': len(items) > limit}


async def read_inbox(connection, ref, params):
    """The authorized logical ref gates access; the repository resolves the selected physical id."""
    await connection.authority.resolve(connection.actor, ref)
    return await asyncio.to_thread(mailbox_page, connection.authority.persistence.mailbox,
                                   params['session_id'], after=params.get('after'), limit=params.get('limit', 3),
                                   expected_root=ref.session_id)
