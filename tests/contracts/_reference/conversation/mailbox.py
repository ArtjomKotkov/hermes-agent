"""The reference does not model interactive-worker launch or mail delivery."""

from persistence.conversation.mailbox import SessionMail
from persistence.core.errors import CapabilityUnsupported

from ..backend import register_repository


class ReferenceMailboxRepository:
    def root(self, session_id: str) -> str:
        raise CapabilityUnsupported('mailbox')

    def worker_parent(self, worker_id: str) -> str | None:
        raise CapabilityUnsupported('mailbox')

    def send(self, sender: str, recipient: str, request_id: str, text: str, *, kind: str | None = None,
             reply_to: str | None = None) -> SessionMail:
        raise CapabilityUnsupported('mailbox')

    def inbox(self, recipient: str, *, after: str | None = None, limit: int = 6,
              expected_root: str | None = None) -> tuple[SessionMail, ...]:
        raise CapabilityUnsupported('mailbox')


register_repository('mailbox', lambda _store: ReferenceMailboxRepository())
