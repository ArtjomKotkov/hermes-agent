import { JsonRpcGatewayError } from '@hermes/shared'
import type { CanonicalMailboxInboxResult } from '@hermes/shared/gateway-types'
import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import * as gateway from '@/store/gateway'
import {
  $sessionResumeRequest,
  _resetSessionOwnerHintsForTests,
  requestSessionResume,
  setSessionOwnerHint
} from '@/store/session'
import { requestForSessionProfile, type SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles, dropSessionState, publishSessionState, recordSessionEventScope } from '@/store/session-states'

import { routeSessionId } from '../routes'
import { useRouteResume } from '../session/hooks/use-route-resume'

import { useSessionMailbox } from './session-mailbox'

function MailboxProbe({ runtimeId }: { runtimeId: string }) {
  const { entries, status } = useSessionMailbox(runtimeId, runtimeId === 'compressed-root' ? 'compressed-tip' : 'main')

  return (
    <>
      {status}
      {entries.map(entry => (
        <div key={entry.key}>{entry.card}</div>
      ))}
    </>
  )
}

const message = {
  id: 'mail1',
  kind: 'report' as const,
  recipient: 'main',
  reply_to: null,
  request_id: 'r',
  sender: 'worker',
  sender_title: 'Review worker',
  sent_at: 0,
  text: 'Review ready.'
}

const inbox: CanonicalMailboxInboxResult = { has_more: false, messages: [message], next_cursor: null }

const remoteOwner = {
  connectionId: 'lab-remote',
  mode: 'remote',
  profile: 'work',
  targetProfile: 'server-work'
} satisfies SessionOwnerRoute

const localOwner = { connectionId: 'local', mode: 'local', profile: 'work' } satisfies SessionOwnerRoute
const clients: QueryClient[] = []

function renderMailbox(runtimeId = 'runtime-main', children?: ReactNode) {
  const client = new QueryClient()
  clients.push(client)

  function tree(id?: string) {
    return (
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/main']}>
          {children}
          {id && <MailboxProbe runtimeId={id} />}
        </MemoryRouter>
      </QueryClientProvider>
    )
  }

  const rendered = render(tree(runtimeId))

  return { show: (id?: string) => rendered.rerender(tree(id)) }
}

async function tick(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

afterEach(() => {
  cleanup()
  clients.splice(0).forEach(client => client.clear())
  dropSessionState('main')
  dropSessionState('compressed-root')
  $sessionResumeRequest.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.restoreAllMocks()
  vi.useRealTimers()
})

it('shows a question without expanding a mailbox or exposing routing metadata', async () => {
  setSessionOwnerHint('main', localOwner)
  vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue({
    ...inbox,
    messages: [
      {
        ...message,
        id: 'private-mail-id',
        request_id: 'private-request-id',
        sender: 'private-sender-id',
        reply_to: 'private-reply-id',
        kind: 'question',
        text: 'Need a decision.'
      }
    ]
  })
  renderMailbox()
  const card = await screen.findByRole('article', { name: 'Attention · Review worker' })
  expect(card.textContent).toContain('Need a decision.')
  expect(card.querySelector('time')).toBeTruthy()
  expect(card.innerHTML).not.toMatch(/private-.*-id/)
  expect(screen.queryByText('Messages from linked chats')).toBeNull()
})

it('follows inbox pages automatically and does not repeat an overlapping message', async () => {
  setSessionOwnerHint('main', localOwner)

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockResolvedValueOnce({ ...inbox, has_more: true, next_cursor: 'mail1' })
    .mockResolvedValueOnce({ ...inbox, messages: [message, { ...message, id: 'mail2', text: 'One follow-up.' }] })

  renderMailbox()
  expect(await screen.findByText('One follow-up.')).toBeTruthy()
  expect(screen.getAllByText('Review ready.')).toHaveLength(1)
  expect(request.mock.calls.map(([, , , params]) => params?.after)).toEqual([null, 'mail1'])
})

it('reconciles deleted sender mail even when the saved cursor still exists', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)
  const surviving = { ...message, id: 'mail2', sender: 'other-worker', text: 'Still available.' }

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockResolvedValueOnce({ has_more: false, messages: [message, surviving], next_cursor: surviving.id })
    .mockImplementation(
      async (_connection, _profile, _method, params) =>
        ({
          has_more: false,
          messages: params?.after ? [] : [surviving],
          next_cursor: surviving.id
        }) as never
    )

  renderMailbox()
  await tick(100)
  expect(screen.getByText('Review ready.')).toBeTruthy()
  await tick(10_000)
  expect(request.mock.lastCall?.[3]?.after).toBe(surviving.id)
  await tick(60_000)
  expect(screen.queryByText('Review ready.')).toBeNull()
  expect(screen.getByText('Still available.')).toBeTruthy()
})

it('continues a large reconciliation at the page budget without dropping surviving cards', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)
  let rows = Array.from({ length: 102 }, (_, index) => ({ ...message, id: `m${index}`, text: `Mail ${index}` }))

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockImplementation(async (_conn, _profile, _method, params) => {
      const start = rows.findIndex(row => row.id === params?.after) + 1
      const messages = rows.slice(start, start + 5)

      return { has_more: start + 5 < rows.length, messages, next_cursor: messages.at(-1)?.id ?? params?.after } as never
    })

  renderMailbox()
  await tick(500)
  expect(screen.getByText('Mail 101')).toBeTruthy()
  rows = rows.slice(1)
  await tick(59_700)
  request.mockClear()

  await tick(150)
  expect(request).toHaveBeenCalledTimes(20)
  expect(request.mock.calls[0]?.[3]?.after).toBeNull()
  expect(screen.getByText('Mail 101')).toBeTruthy()

  await tick(250)
  expect(request.mock.lastCall?.[3]?.after).toBe('m100')
  expect(screen.queryByText('Mail 0')).toBeNull()
  expect(screen.getAllByRole('article')).toHaveLength(101)
})

it('drops stale mail and immediately restarts when deletion invalidates the saved cursor', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)
  const restarted = Promise.withResolvers<CanonicalMailboxInboxResult>()

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockResolvedValueOnce({ ...inbox, next_cursor: message.id })
    .mockRejectedValueOnce(
      new JsonRpcGatewayError('mailbox_invalid_cursor', {
        code: 4001,
        data: { reason: 'mailbox_invalid_cursor' }
      })
    )
    .mockReturnValueOnce(restarted.promise)

  renderMailbox()
  await tick(100)
  expect(screen.getByText('Review ready.')).toBeTruthy()
  await tick(10_000)
  expect(request.mock.calls.map(([, , , params]) => params?.after)).toEqual([null, message.id, null])
  expect(screen.queryByText('Review ready.')).toBeNull()

  restarted.resolve({ has_more: false, messages: [], next_cursor: null })
  await tick(100)
  expect(screen.queryByRole('article')).toBeNull()
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
})

it('does not display a sender ID when an untitled chat uses it as a fallback', async () => {
  setSessionOwnerHint('main', localOwner)
  vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue({
    ...inbox,
    messages: [{ ...message, sender: 'private-sender-uuid', sender_title: 'private-sender-uuid' }]
  })
  renderMailbox()
  expect(await screen.findByText('Review ready.')).toBeTruthy()
  expect(screen.queryByText(/private-sender-uuid/)).toBeNull()
})

it('shows Retry and recovers on the next poll after a transient inbox failure', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockRejectedValueOnce(new Error('Connection closed'))
    .mockResolvedValue(inbox)

  renderMailbox()

  await tick(100)
  expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
  await tick(10_100)
  expect(request).toHaveBeenCalledTimes(2)
  expect(screen.getByText('Review ready.')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
})

it('lets the user retry before the next poll', async () => {
  setSessionOwnerHint('main', localOwner)

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockRejectedValueOnce(new Error('Connection closed'))
    .mockResolvedValue(inbox)

  renderMailbox()

  fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
  expect(await screen.findByText('Review ready.')).toBeTruthy()
  expect(request).toHaveBeenCalledTimes(2)
})

it.each(['permission_denied', 'not_found', 'profile_mismatch'])('evicts cached mail on %s', async reason => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockResolvedValueOnce(inbox)
    .mockRejectedValueOnce(new JsonRpcGatewayError(reason, { code: 4001, data: { reason } }))
    .mockRejectedValueOnce(new Error('Connection closed'))
    .mockResolvedValueOnce({ ...inbox, messages: [{ ...message, id: 'mail2', text: 'Authorized again.' }] })

  renderMailbox()
  await tick(100)
  expect(screen.getByText('Review ready.')).toBeTruthy()

  await tick(10_000)
  expect(screen.queryByRole('article')).toBeNull()
  expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
  expect(request.mock.calls.map(([, , , params]) => params?.after)).toEqual([null, message.id])

  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await tick(100)
  expect(screen.queryByRole('article')).toBeNull()
  expect(request.mock.lastCall?.[3]?.after).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await tick(100)
  expect(screen.queryByText('Review ready.')).toBeNull()
  expect(screen.getByText('Authorized again.')).toBeTruthy()
})

it('does not poll or retry a backend that explicitly lacks the inbox method', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockRejectedValue(new JsonRpcGatewayError('Method not found', { code: -32601 }))

  const { show } = renderMailbox()

  await tick(100)
  show()
  show('runtime-main')
  await tick(30_000)
  expect(request).toHaveBeenCalledTimes(1)
  expect(screen.queryByText('Messages from linked chats')).toBeNull()
})

it('reads the stored session through its owner and sends the backend profile alias', async () => {
  setSessionOwnerHint('main', remoteOwner)
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue(inbox)
  renderMailbox()

  expect(await screen.findByText('Review ready.')).toBeTruthy()
  expect(request).toHaveBeenCalledWith(
    'lab-remote',
    'work',
    'session.mailbox.inbox',
    {
      after: null,
      limit: 5,
      profile: 'server-work',
      session_id: 'main'
    },
    undefined,
    expect.any(AbortSignal)
  )
})

it('does not read from either backend if the stored owner is ambiguous', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)
  setSessionOwnerHint('main', remoteOwner)
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue(inbox)
  renderMailbox()

  await tick(10_100)
  expect(request).not.toHaveBeenCalled()
  expect(screen.queryByText('Messages from linked chats')).toBeNull()
})

it('does not treat a background event for a colliding canonical ID as the displayed owner', async () => {
  vi.useFakeTimers()
  setSessionOwnerHint('main', localOwner)
  setSessionOwnerHint('main', remoteOwner)
  // Canonical gateways use the same ID for the stored session and runtime.
  recordSessionEventScope({ ...remoteOwner, profile: remoteOwner.targetProfile, session_id: 'main' })
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue(inbox)
  renderMailbox('main')

  await tick(100)
  expect(request).not.toHaveBeenCalled()
  expect(screen.queryByText('Review ready.')).toBeNull()
})

it.each([true, false])(
  'does not use the runtime ledger to pick a compressed tip owner (displayed scope: %s)',
  async scoped => {
    vi.useFakeTimers()
    setSessionOwnerHint('compressed-tip', localOwner)
    setSessionOwnerHint('compressed-tip', remoteOwner)

    if (scoped) {
      publishSessionState('compressed-root', {
        ...createClientSessionState('compressed-root'),
        transcriptProvenance: {
          connectionId: localOwner.connectionId,
          coverage: 'latest-page',
          lineageRootId: 'compressed-root',
          profile: localOwner.profile,
          source: 'persisted-display',
          storedSessionId: 'compressed-tip'
        }
      })
    }

    recordSessionEventScope({ ...remoteOwner, profile: remoteOwner.targetProfile, session_id: 'compressed-root' })

    const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockResolvedValue(inbox)
    renderMailbox('compressed-root')
    await tick(100)

    if (scoped) {
      expect(screen.getByText('Review ready.')).toBeTruthy()
      expect(request).toHaveBeenCalledExactlyOnceWith(
        'local',
        'work',
        'session.mailbox.inbox',
        { after: null, limit: 5, profile: 'work', session_id: 'compressed-tip' },
        undefined,
        expect.any(AbortSignal)
      )
    } else {
      expect(request).not.toHaveBeenCalled()
      expect(screen.queryByText('Review ready.')).toBeNull()
    }
  }
)

it('drops the previous inbox and its cursor immediately when swapping same-ID sessions', async () => {
  setSessionOwnerHint('main', localOwner)
  setSessionOwnerHint('main', remoteOwner)
  const state = createClientSessionState('main')

  function publishTranscript(owner: SessionOwnerRoute) {
    publishSessionState('main', {
      ...state,
      transcriptProvenance: {
        connectionId: owner.connectionId,
        coverage: 'latest-page',
        lineageRootId: null,
        profile: owner.targetProfile ?? owner.profile,
        source: 'persisted-display',
        storedSessionId: 'main'
      }
    })
  }

  publishTranscript(localOwner)
  const remoteReply = Promise.withResolvers<CanonicalMailboxInboxResult>()

  const request = vi
    .spyOn(gateway, 'requestGatewayForAgent')
    .mockResolvedValueOnce({ ...inbox, has_more: true, next_cursor: 'mail1' })
    .mockResolvedValueOnce({ ...inbox, messages: [{ ...message, id: 'mail2', text: 'Private local second page' }] })
    .mockReturnValueOnce(remoteReply.promise)

  renderMailbox('main')

  expect(await screen.findByText('Private local second page')).toBeTruthy()

  act(() => requestSessionResume('main', remoteOwner))
  expect(screen.queryByText('Private local second page')).toBeNull()
  expect(screen.queryByText('Review ready.')).toBeNull()
  expect(request).toHaveBeenCalledTimes(2)

  act(() => publishTranscript(remoteOwner))
  expect(request).toHaveBeenLastCalledWith(
    'lab-remote',
    'work',
    'session.mailbox.inbox',
    {
      after: null,
      limit: 5,
      profile: 'server-work',
      session_id: 'main'
    },
    undefined,
    expect.any(AbortSignal)
  )
  remoteReply.resolve({ ...inbox, messages: [{ ...message, text: 'Remote mailbox message' }] })
  expect(await screen.findByText('Remote mailbox message')).toBeTruthy()
  expect(screen.queryByText('Private local second page')).toBeNull()
})

it.each([
  { transientFailure: false, tileOnly: false },
  { transientFailure: true, tileOnly: false },
  { transientFailure: false, tileOnly: true }
])(
  'opens the exact sender with a same-ID twin ($transientFailure, tile-only: $tileOnly)',
  async ({ transientFailure, tileOnly }) => {
    vi.useFakeTimers()
    setSessionOwnerHint('main', remoteOwner)

    if (!tileOnly) {
      setSessionOwnerHint('worker', localOwner)
    }

    setSessionOwnerHint('worker', remoteOwner)

    const senders = new Map([
      ['local/work/worker', 'Wrong local sender'],
      ['lab-remote/server-work/worker', 'Mailbox sender']
    ])

    let failResume = transientFailure

    const gatewayRequest = vi
      .spyOn(gateway, 'requestGatewayForAgent')
      .mockImplementation(async (connection, _profile, method, params) => {
        if (method === 'session.mailbox.inbox') {
          return inbox as never
        }

        if (failResume) {
          failResume = false
          throw new Error('Connection closed')
        }

        return senders.get(`${connection}/${params?.profile}/${params?.session_id}`) as never
      })

    const resumeSession = vi.fn(
      (id: string, _replace: boolean, owner?: SessionOwnerRoute, options?: { authoritativeSnapshot?: boolean }) =>
        requestForSessionProfile(owner, async () => senders.get(`local/work/${id}`) as never, 'session.resume', {
          omit_messages: !options?.authoritativeSnapshot,
          profile: owner?.profile ?? 'work',
          session_id: id
        })
    )

    const activeId: { current: string | null } = { current: 'runtime-main' }
    const selectedId = { current: 'main' }
    const bindings = { current: new Map([['main', 'runtime-main']]) }
    const creating = { current: false }

    function RouteResumeProbe() {
      const { key, pathname } = useLocation()
      const sessionResumeRequest = useStore($sessionResumeRequest)
      const [failedId, setFailedId] = useState<string | null>(null)

      const resume = async (...args: Parameters<typeof resumeSession>) => {
        selectedId.current = args[0]
        activeId.current = null
        setFailedId(null)

        try {
          await resumeSession(...args)
        } catch {
          setFailedId(args[0])
        }
      }

      useRouteResume({
        activeSessionId: activeId.current,
        activeSessionIdRef: activeId,
        creatingSessionRef: creating,
        currentView: 'chat',
        freshDraftReady: false,
        gatewayState: 'open',
        location: { key, pathname },
        resumeExhaustedSessionId: null,
        resumeFailedSessionId: failedId,
        resumeSession: resume,
        routedSessionId: routeSessionId(pathname),
        runtimeIdByStoredSessionIdRef: bindings,
        selectedStoredSessionId: selectedId.current,
        selectedStoredSessionIdRef: selectedId,
        sessionResumeRequest,
        startFreshSessionDraft: vi.fn()
      })

      return null
    }

    renderMailbox('runtime-main', <RouteResumeProbe />)
    await tick(100)
    const tiles = $sessionTiles.get()

    try {
      if (tileOnly) {
        $sessionTiles.set([...tiles, { storedSessionId: 'worker', ownerRoute: localOwner } as (typeof tiles)[number]])
      }

      fireEvent.click(screen.getByRole('button', { name: 'Open sender chat' }))
    } finally {
      $sessionTiles.set(tiles)
    }

    expect(resumeSession).toHaveBeenCalledExactlyOnceWith('worker', true, remoteOwner, { authoritativeSnapshot: true })

    if (transientFailure) {
      await tick(0)
      await tick(1_000)
      expect(resumeSession).toHaveBeenCalledTimes(2)
      expect(resumeSession).toHaveBeenLastCalledWith('worker', true, remoteOwner, { authoritativeSnapshot: true })
    }

    await expect(resumeSession.mock.results.at(-1)?.value).resolves.toBe('Mailbox sender')
    expect(
      gatewayRequest.mock.calls.filter(([, , method]) => method === 'session.resume').map(([connection]) => connection)
    ).toEqual(transientFailure ? ['lab-remote', 'lab-remote'] : ['lab-remote'])
  }
)
