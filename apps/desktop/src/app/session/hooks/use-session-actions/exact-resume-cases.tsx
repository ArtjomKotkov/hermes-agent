import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import type { ComponentType } from 'react'
import { MemoryRouter } from 'react-router'
import { expect, it, vi } from 'vitest'

import { useSessionMailbox } from '@/app/chat/session-mailbox'
import type { ClientSessionState } from '@/app/types'
import { revealTreePane } from '@/components/pane-shell/tree/store'
import { getLatestSessionMessages, getSession, type SessionInfo, setSessionUnreadRemote } from '@/hermes'
import { requestGatewayForAgent } from '@/store/gateway'
import {
  $activeSessionId, $lastReadAtBySessionId, $messages, $sessions, $unreadFinishedSessionIds,
  setMessages, setSelectedStoredSessionId, setSessionOwnerHint, setSessions
} from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { $sessionTiles, dropSessionState, publishSessionState } from '@/store/session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers } from '@/store/session-unread'
import { deferred } from '@/test/deferred'

type Resume = (
  storedSessionId: string, replaceRoute?: boolean, ownerRoute?: SessionProfileRoute,
  options?: { authoritativeSnapshot?: boolean }
) => Promise<unknown>

interface ResumeHarnessProps {
  onReady: (resume: Resume) => void
  onStateUpdate?: (sessionId: string, state: ClientSessionState) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}

export function storedSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    ended_at: null,
    id: 'stored-1',
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 0,
    model: null,
    output_tokens: 0,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: 'stored',
    tool_call_count: 0,
    ...overrides
  }
}

export function registerExactResumeCases(ResumeHarness: ComponentType<ResumeHarnessProps>) {
  it('keeps a same-ID tile on another source open when resuming the sender in main', async () => {
    const id = 'shared-tiled-sender'
    const owner = { connectionId: 'lab-remote', mode: 'remote', profile: 'work', targetProfile: 'server-work' } as const

    const tile = {
      ownerRoute: { connectionId: 'local', mode: 'local', profile: 'default' } as const,
      storedSessionId: id
    }

    const oldTiles = $sessionTiles.get()

    try {
      setSelectedStoredSessionId(null)
      $sessionTiles.set([tile])
      vi.mocked(getSession).mockResolvedValue(storedSession({ id, profile: owner.targetProfile }))
      vi.mocked(requestGatewayForAgent).mockResolvedValue({ messages: [], session_id: id, stored_session_id: id } as never)
      const onReady = vi.fn<ResumeHarnessProps['onReady']>()
      render(<ResumeHarness onReady={onReady} requestGateway={vi.fn()} />)
      vi.mocked(revealTreePane).mockClear()

      await act(async () => {
        await onReady.mock.lastCall![0](id, true, owner, { authoritativeSnapshot: true })
      })

      expect($sessionTiles.get()).toEqual([tile])
      expect($activeSessionId.get()).toBe(id)
      expect(revealTreePane).toHaveBeenCalledWith('workspace')
    } finally {
      cleanup()
      setSelectedStoredSessionId(null)
      $sessionTiles.set(oldTiles)
    }
  })

  it('does not acknowledge the unread state of a same-ID twin during an exact-owner resume', async () => {
    const id = 'shared-unread-sender'
    const owner = { connectionId: 'lab-remote', mode: 'remote', profile: 'work', targetProfile: 'server-work' } as const
    const twin = storedSession({ connection_id: 'local', id, message_count: 2, profile: 'default', unread: true })
    const oldSeen = $sessionSeenCounts.get()
    const oldMarkers = $unreadFinishedMarkers.get()
    const oldUnread = $unreadFinishedSessionIds.get()
    const oldLastRead = $lastReadAtBySessionId.get()

    try {
      setSelectedStoredSessionId(null)
      setSessions([twin])
      vi.mocked(setSessionUnreadRemote).mockClear()
      $sessionSeenCounts.set({ default: { [id]: 1 } })
      $unreadFinishedMarkers.set({ default: [id] })
      $unreadFinishedSessionIds.set([id])
      vi.mocked(getSession).mockResolvedValue(storedSession({ id, profile: owner.targetProfile }))
      vi.mocked(requestGatewayForAgent).mockResolvedValue({ messages: [], session_id: id, stored_session_id: id } as never)
      const onReady = vi.fn<ResumeHarnessProps['onReady']>()
      render(<ResumeHarness onReady={onReady} requestGateway={vi.fn()} />)

      await act(async () => {
        await onReady.mock.lastCall![0](id, true, owner, { authoritativeSnapshot: true })
      })

      expect($activeSessionId.get()).toBe(id)
      expect(setSessionUnreadRemote).not.toHaveBeenCalled()
      expect($sessions.get()).toEqual([twin])
      expect($unreadFinishedSessionIds.get()).toContain(id)
      expect($lastReadAtBySessionId.get()).toBe(oldLastRead)
      expect($unreadFinishedMarkers.get().default).toEqual([id])
      // A list refresh must not acknowledge the twin as the on-screen row.
      act(() => setSessions([{ ...twin, message_count: 3 }]))
      expect($sessionSeenCounts.get().default?.[id]).toBe(1)
      expect($unreadFinishedMarkers.get().default).toEqual([id])
      expect($unreadFinishedSessionIds.get()).toContain(id)
    } finally {
      cleanup()
      setSelectedStoredSessionId(null)
      $sessionSeenCounts.set(oldSeen)
      $unreadFinishedMarkers.set(oldMarkers)
      $unreadFinishedSessionIds.set(oldUnread)
      $lastReadAtBySessionId.set(oldLastRead)
    }
  })

  it.each(['verified', 'empty', 'wrong session', 'omitted'] as const)(
    'uses only a verified scoped resume to resolve the displayed mailbox of a same-ID twin (%s)',
    async kind => {
      const id = `mailbox-worker-${kind.replace(' ', '-')}`
      const empty = kind === 'empty'
      setMessages([])
      const owner = { connectionId: 'lab-remote', mode: 'remote', profile: 'work', targetProfile: 'server-work' } as const
      const otherOwner = { connectionId: 'local', mode: 'local', profile: 'work' } as const
      setSessionOwnerHint(id, otherOwner)
      setSessionOwnerHint(id, owner)
      setSessions([storedSession({ connection_id: otherOwner.connectionId, id, message_count: 1, profile: 'work' })])
      vi.mocked(getSession).mockResolvedValue(storedSession({ id, message_count: empty ? 0 : 1, profile: owner.targetProfile }))
      vi.mocked(getLatestSessionMessages).mockRejectedValue(new Error('No REST transcript'))
      const snapshot = deferred<unknown>()
      vi.mocked(requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) => {
        if (method === 'session.resume') {
          return (await snapshot.promise) as never
        }

        if (method === 'session.mailbox.inbox') {
          return {
            has_more: false,
            messages: [{ id: 'mail-1', kind: 'report', sender: 'parent', sender_title: 'Parent', text: 'Worker inbox' }],
            next_cursor: null
          } as never
        }

        throw new Error(`unexpected ${method}`)
      })

      const onReady = vi.fn<ResumeHarnessProps['onReady']>()
      const client = new QueryClient()

      function MailboxProbe() {
        const { entries } = useSessionMailbox(id, id)

        return <>{entries.map(entry => <div key={entry.key}>{entry.card}</div>)}</>
      }

      try {
        render(
          <QueryClientProvider client={client}>
            <MemoryRouter>
              <ResumeHarness onReady={onReady} onStateUpdate={publishSessionState} requestGateway={vi.fn()} />
              <MailboxProbe />
            </MemoryRouter>
          </QueryClientProvider>
        )
        const resume = onReady.mock.lastCall![0]
        let opening: Promise<unknown> | undefined
        await act(async () => {
          opening = resume(id, true, owner, { authoritativeSnapshot: true })
        })
        await waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalledWith(
          owner.connectionId, owner.profile, 'session.resume',
          expect.objectContaining({ omit_messages: false, profile: owner.targetProfile, session_id: id })
        ), { timeout: 1_000 })
        expect(screen.queryByText('Worker inbox')).toBeNull()

        await act(async () => {
          snapshot.resolve({
            message_count: empty ? 0 : 1,
            messages: empty || kind === 'omitted' ? [] : [{ content: 'Exact sender transcript', role: 'user', timestamp: 1 }],
            messages_omitted: kind === 'omitted',
            running: false,
            session_id: id,
            stored_session_id: kind === 'wrong session' ? 'different-worker' : id
          })
          await opening
        })

        const mailboxCalls = vi.mocked(requestGatewayForAgent).mock.calls.filter(([, , method]) => method === 'session.mailbox.inbox')

        if (kind === 'verified' || empty) {
          expect(getLatestSessionMessages).not.toHaveBeenCalled()

          if (empty) {
            expect($messages.get()).toEqual([])
          } else {
            expect(JSON.stringify($messages.get())).toContain('Exact sender transcript')
          }

          expect(await screen.findByText('Worker inbox', {}, { timeout: 1_000 })).toBeTruthy()
          expect(mailboxCalls).toEqual([[
            owner.connectionId, owner.profile, 'session.mailbox.inbox',
            { after: null, limit: 5, profile: owner.targetProfile, session_id: id }, undefined, expect.any(AbortSignal)
          ]])
        } else {
          expect(screen.queryByText('Worker inbox')).toBeNull()
          expect(JSON.stringify($messages.get())).not.toContain('Exact sender transcript')
          expect(mailboxCalls).toEqual([])
        }
      } finally {
        cleanup()
        client.clear()
        dropSessionState(id)
      }
    }
  )
}
