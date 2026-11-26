import { fetchStoredTranscriptAcrossBackends } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { markStoredTranscriptReadOnly } from '@/store/read-only-transcript'
import { setMessages } from '@/store/session'
import { isSessionOwnerResolutionError } from '@/store/session-owner-resolution'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import { reconcileAuthoritativeMessages } from './resume-reconcile'

interface ReadOnlyResume {
  capturedOwner?: SessionOwnerRoute
  error: unknown
  fallbackError: unknown
  isCurrent: () => boolean
  readMessages: () => ChatMessage[]
  previousMessages: () => ChatMessage[]
  onReadOnly: () => void
  storedSessionId: string
}

/** Only an unscoped resume may search other sources for a read-only transcript. */
export function tryReadOnlyResume(options: ReadOnlyResume): Promise<boolean> | null {
  return options.capturedOwner || !isSessionOwnerResolutionError(options.error) ? null : paintReadOnlyResume(options)
}

async function paintReadOnlyResume({
  fallbackError, isCurrent, readMessages, previousMessages, onReadOnly, storedSessionId
}: ReadOnlyResume): Promise<boolean> {
  let painted = !fallbackError && readMessages().length > 0

  if (!painted) {
    const stored = await fetchStoredTranscriptAcrossBackends(storedSessionId).catch(() => null)

    if (!isCurrent()) {
      return true
    }

    if (stored && stored.messages.length > 0) {
      setMessages(reconcileAuthoritativeMessages(stored.messages, previousMessages()))
      painted = true
    }
  }

  if (painted) {
    markStoredTranscriptReadOnly(storedSessionId)
    onReadOnly()
  }

  return painted
}
