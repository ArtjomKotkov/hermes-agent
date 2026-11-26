import { jsonRpcErrorReason, JsonRpcGatewayError } from '@hermes/shared'
import type { CanonicalMailboxInboxResult } from '@hermes/shared/gateway-types'
import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo } from 'react'
import { useNavigate } from 'react-router'

import type { PersistedDisplayTranscriptProvenance } from '@/app/types'
import { noTimedEntries } from '@/components/assistant-ui/thread/timed-thread-entry'
import { useI18n } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $webappSignedOut } from '@/store/boot'
import { $connectionWires, connectionWire } from '@/store/connection-wire'
import {
  $cronSessions,
  $messagingSessions,
  $sessionResumeRequest,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  ownerLookupSessionRows,
  requestSessionResume,
  sessionMatchesStoredId
} from '@/store/session'
import {
  isSessionOwnerRoute,
  requestForSessionProfile,
  type SessionOwnerRoute,
  sessionOwnerRouteFromRow
} from '@/store/session-request-router'
import { $sessionStates, ownerConnectionMode, runtimeSessionOwner, sessionTileOwnerRoute } from '@/store/session-states'

import { openSession } from '../open-session'

const labels = {
  en: {
    error: 'Could not refresh messages from linked chats.',
    open: 'Open sender chat',
    question: 'Attention',
    reply: 'Reply',
    report: 'Report',
    retry: 'Retry',
    untitled: 'Linked chat'
  },
  ru: {
    error: 'Не удалось обновить сообщения из связанных чатов.',
    open: 'Открыть чат отправителя',
    question: 'Внимание',
    reply: 'Ответ',
    report: 'Отчёт',
    retry: 'Повторить',
    untitled: 'Связанный чат'
  }
}

const backendProfile = (owner: SessionOwnerRoute) => owner.targetProfile ?? owner.profile

function sameOwnerSource(owner: SessionOwnerRoute, source: SessionOwnerRoute): boolean {
  return (
    owner.connectionId === source.connectionId &&
    (owner.profile === source.profile || backendProfile(owner) === source.profile)
  )
}

function storedMailboxOwners(storedSessionId: string): SessionOwnerRoute[] {
  const owners = getSessionOwnerHints(storedSessionId)

  for (const row of ownerLookupSessionRows()) {
    if (!sessionMatchesStoredId(row, storedSessionId)) {
      continue
    }

    const owner = sessionOwnerRouteFromRow(row)

    if (owner && !owners.some(candidate => sameOwnerSource(candidate, owner))) {
      owners.push(owner)
    }
  }

  return owners
}

function mailboxOwner(
  storedSessionId: string,
  runtimeId: string,
  transcript: PersistedDisplayTranscriptProvenance | undefined
): SessionOwnerRoute | undefined {
  if (transcript && transcript.storedSessionId !== storedSessionId) {
    return undefined
  }

  const owners = storedMailboxOwners(storedSessionId)

  // A source-scoped transcript proves which twin the user actually sees.
  if (transcript?.connectionId) {
    const displayed = owners.filter(
      owner => owner.connectionId === transcript.connectionId && backendProfile(owner) === transcript.profile
    )

    return displayed.length === 1 ? displayed[0] : undefined
  }

  // A twin can overwrite the ledger for the logical root even when the
  // selected physical tip has a different ID. The ledger can veto, not pick.
  const runtime = runtimeSessionOwner(runtimeId)
  const owner = owners.length === 1 ? owners[0] : undefined

  if (!owner || (isSessionOwnerRoute(runtime) && !sameOwnerSource(owner, runtime))) {
    return undefined
  }

  return owner
}

interface Inbox {
  messages: CanonicalMailboxInboxResult['messages']
  cursor: string | null
  more: boolean
  reconcileAt: number | null
  visibleUntilReconciled?: Inbox['messages']
}

const MAX_PAGES_PER_REFRESH = 20
const RECONCILE_INTERVAL_MS = 60_000
const emptyInbox: Inbox = { messages: [], cursor: null, more: false, reconcileAt: null }

function inboxRefreshStart(previous?: Inbox): Inbox {
  // The tail cursor cannot report deletions. Periodically scan from the head
  // while keeping the snapshot visible until that scan completes.
  if (previous?.reconcileAt != null && Date.now() >= previous.reconcileAt) {
    return { ...emptyInbox, visibleUntilReconciled: previous.messages }
  }

  return previous ?? emptyInbox
}

function invalidateInboxOnRefusal(error: unknown, invalidate: () => void): boolean {
  const invalidCursor = jsonRpcErrorReason(error) === 'mailbox_invalid_cursor'

  // An authoritative refusal is not a transient transport failure.
  if (invalidCursor || (error instanceof JsonRpcGatewayError && error.code === 4001) || isMissingRpcMethod(error)) {
    invalidate()
  }

  return invalidCursor
}

function mailboxNextCursor(page: CanonicalMailboxInboxResult, cursor: string | null): string | null {
  const next = page.next_cursor ?? page.messages.at(-1)?.id ?? cursor

  if (page.has_more && (!next || next === cursor)) {
    throw new Error('Mailbox pagination did not advance')
  }

  return next
}

export function useSessionMailbox(runtimeId: string | null, storedSessionId: string | null) {
  useStore($sessions)
  useStore($cronSessions)
  useStore($messagingSessions)
  useStore($unlistedSessionOwnerRows)
  useStore($connectionWires)
  const signedOut = useStore($webappSignedOut)
  const resume = useStore($sessionResumeRequest)

  const transcript = useStoreSelector($sessionStates, states =>
    runtimeId ? states[runtimeId]?.transcriptProvenance : undefined
  )

  const owner = runtimeId && storedSessionId ? mailboxOwner(storedSessionId, runtimeId, transcript) : undefined

  // An explicit same-ID resume can name the next owner before its transcript
  // replaces the current one. Hide the old mailbox during that gap.
  const requestedOwner = resume && resume.sessionId === storedSessionId ? resume.ownerRoute : undefined

  const scope =
    signedOut ||
    !owner ||
    connectionWire(owner) === 'legacy' ||
    (requestedOwner &&
      (requestedOwner.connectionId !== owner.connectionId ||
        requestedOwner.profile !== owner.profile ||
        backendProfile(requestedOwner) !== backendProfile(owner)))
      ? null
      : JSON.stringify([
          ownerConnectionMode(owner),
          owner.connectionId,
          owner.profile,
          backendProfile(owner),
          storedSessionId
        ])

  const navigate = useNavigate()
  const { locale } = useI18n()
  const copy = locale === 'ru' ? labels.ru : labels.en
  const client = useQueryClient()

  const { data, error, isFetching, refetch } = useQuery<Inbox>({
    queryKey: ['session-mailbox-feed', scope],
    async queryFn({ queryKey, signal }) {
      if (!scope || !owner || !storedSessionId) {
        throw new Error('Mailbox requires an exact session owner')
      }

      const previous = client.getQueryData<Inbox>(queryKey)

      let { visibleUntilReconciled, reconcileAt, cursor, messages: baseMessages } = inboxRefreshStart(previous)
      let more = false
      let restarted = false
      let updatedMessages: Map<string, Inbox['messages'][number]> | undefined

      for (let pages = 0; pages < MAX_PAGES_PER_REFRESH;) {
        signal.throwIfAborted()

        let page: CanonicalMailboxInboxResult

        try {
          page = await requestForSessionProfile<CanonicalMailboxInboxResult>(
            owner,
            () => Promise.reject(new Error('Mailbox requires an exact session owner')),
            'session.mailbox.inbox',
            {
              after: cursor,
              limit: 5,
              profile: owner.profile,
              session_id: storedSessionId
            },
            undefined,
            signal
          )
        } catch (error) {
          signal.throwIfAborted()

          if (invalidateInboxOnRefusal(error, () => client.setQueryData(queryKey, emptyInbox)) && cursor && !restarted) {
            restarted = true
            cursor = null
            reconcileAt = null
            visibleUntilReconciled = undefined
            baseMessages = emptyInbox.messages
            updatedMessages = undefined

            continue
          }

          throw error
        }

        signal.throwIfAborted()
        pages++

        if (page.messages.length) {
          updatedMessages ??= new Map(baseMessages.map(message => [message.id, message]))

          for (const message of page.messages) {
            updatedMessages.set(message.id, message)
          }
        }

        cursor = mailboxNextCursor(page, cursor)
        more = page.has_more

        if (!more) {
          break
        }
      }

      if (!more) {
        reconcileAt ??= Date.now() + RECONCILE_INTERVAL_MS
      }

      return {
        messages: updatedMessages ? [...updatedMessages.values()] : baseMessages,
        cursor,
        more,
        reconcileAt,
        visibleUntilReconciled: more ? visibleUntilReconciled : undefined
      }
    },
    enabled: query => Boolean(scope) && !isMissingRpcMethod(query.state.error),
    retry: false,
    refetchInterval: query =>
      isMissingRpcMethod(query.state.error) ? false : !query.state.error && query.state.data?.more ? 250 : 10_000
  })

  const entries = useMemo(() => {
    if (!scope || !owner || !data || isMissingRpcMethod(error)) {
      return noTimedEntries
    }

    const time = new Intl.DateTimeFormat(locale, { hour: '2-digit', minute: '2-digit' })

    function openSender(sender: string, senderOwner: SessionOwnerRoute) {
      // Sender IDs inherit the inbox's profile; a bare ID can match a tab or
      // sidebar row on another source. Bypass the ID-keyed warm cache if there's
      // a known twin so only the pinned owner's transcript can be loaded.
      const tileOwner = sessionTileOwnerRoute(sender)
      const owners = storedMailboxOwners(sender)

      if (tileOwner) {
        owners.push(tileOwner)
      }

      const hasTwin = owners.some(
        candidate =>
          candidate.connectionId !== senderOwner.connectionId ||
          backendProfile(candidate) !== backendProfile(senderOwner)
      )

      requestSessionResume(sender, senderOwner, hasTwin ? { authoritativeSnapshot: true } : undefined)
      openSession(sender, navigate, 'main', undefined, { skipUnscopedSideEffects: hasTwin })
    }

    return (data.visibleUntilReconciled ?? data.messages).map(message => {
      const date = new Date(message.sent_at * 1000)
      // Older gateway builds substitute the raw sender ID for an untitled chat.
      const title = message.sender_title.trim()
      const heading = `${copy[message.kind]} · ${title && title !== message.sender ? title : copy.untitled}`

      return {
        key: `linked-chat:${message.id}`,
        sentAt: date.getTime(),
        card: (
          <article
            aria-label={heading}
            className={
              message.kind === 'question'
                ? 'min-w-0 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm'
                : 'min-w-0 rounded-xl border border-border bg-muted/30 px-4 py-3 text-sm'
            }
          >
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
              <span className="font-medium wrap-anywhere">{heading}</span>
              {Number.isFinite(date.getTime()) && (
                <time className="text-xs text-muted-foreground" dateTime={date.toISOString()}>
                  {time.format(date)}
                </time>
              )}
            </div>
            <p className="mt-1 whitespace-pre-wrap wrap-anywhere" dir="auto">
              {message.text}
            </p>
            <button
              className="mt-2 min-h-8 text-xs underline"
              onClick={() => openSender(message.sender, owner)}
              type="button"
            >
              {copy.open}
            </button>
          </article>
        )
      }
    })
  }, [copy, data, error, locale, navigate, owner, scope])

  return {
    entries,
    status:
      scope && error && !isMissingRpcMethod(error) ? (
        <div className="flex gap-2 pb-3 text-sm" role="status">
          {copy.error}
          <button className="underline" disabled={isFetching} onClick={() => void refetch()} type="button">
            {copy.retry}
          </button>
        </div>
      ) : null
  }
}
