"""Passive mail between a server-bound interactive worker and its parent."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class SessionMail:
    id: str
    sender: str
    recipient: str
    request_id: str
    sender_title: str
    text: str
    kind: str
    reply_to: str | None
    sent_at: float


@runtime_checkable
class MailboxRepository(Protocol):
    """Callers supply a trusted session identity (not a sender chosen by the model or viewer)."""

    def root(self, session_id: str) -> str: ...

    def worker_parent(self, worker_id: str) -> str | None: ...

    def has_active_link(self, session_id: str) -> bool: ...

    def send(self, sender: str, recipient: str, request_id: str, text: str, *, kind: str | None = None,
             reply_to: str | None = None) -> SessionMail: ...

    def inbox(self, recipient: str, *, after: str | None = None, limit: int = 6,
              expected_root: str | None = None) -> tuple[SessionMail, ...]: ...
