import type { SessionInfo, SessionResumeResult } from '@/hermes'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, closeSessionTile, frontMainIfSelected } from '@/store/session-states'
import { sameSessionOwner } from '@/store/session-tile-identity'

import type { ResumeAttemptOptions } from './resume-latches'
import { createPersistedDisplayTranscriptProvenance, type TranscriptProvenanceScope } from './transcript-provenance'

type ExactScope = { connectionId: string; profile: string }

export function exactResumeSelection(
  storedSessionId: string,
  selectedStoredSessionId: string | null,
  runtimeId: string | null,
  capturedOwner: SessionOwnerRoute | undefined,
  options: ResumeAttemptOptions | undefined
) {
  const exactSnapshotOwner = options?.authoritativeSnapshot && capturedOwner?.connectionId ? capturedOwner : undefined

  const exactSnapshotScope = exactSnapshotOwner ? {
    connectionId: exactSnapshotOwner.connectionId,
    profile: exactSnapshotOwner.targetProfile ?? exactSnapshotOwner.profile
  } : undefined

  const displayed = runtimeId ? $sessionStates.get()[runtimeId]?.transcriptProvenance : undefined

  return {
    exactSnapshotOwner,
    exactSnapshotScope,
    selectionOptions: exactSnapshotScope ? { skipUnscopedSideEffects: true } : undefined,
    metadataOptions: exactSnapshotScope ? { skipScopedCacheWrite: true } : undefined,
    resumedSameSelectedSession:
      selectedStoredSessionId === storedSessionId &&
      (!exactSnapshotScope || (displayed?.storedSessionId === storedSessionId &&
        displayed.connectionId === exactSnapshotScope.connectionId && displayed.profile === exactSnapshotScope.profile))
  }
}

/** The workspace takes over matching tiles synchronously before resume awaits. */
export function reconcileResumeTiles(storedSessionId: string, owner?: SessionOwnerRoute) {
  const tiles = $sessionTiles.get().filter(tile => tile.storedSessionId === storedSessionId)

  if (!tiles.length) {
    return
  }

  if (!owner || tiles.every(tile => sameSessionOwner(tile.ownerRoute, owner))) {
    closeSessionTile(storedSessionId)
  } else {
    // The bare-ID selection listener defers to the other source's tile.
    frontMainIfSelected(storedSessionId)
  }
}

export function assertExactResumeSnapshot(scope: ExactScope | undefined, storedId: string, resumed: SessionResumeResult) {
  if (!scope) {
    return
  }

  const found = resumed.stored_session_id ?? resumed.info?.stored_session_id ?? resumed.session_key ?? resumed.resumed

  if (found !== storedId || !resumed.session_id || resumed.messages_omitted || !Array.isArray(resumed.messages)) {
    throw new Error('Scoped session resume did not return the requested transcript')
  }
}

export function assertExactFallback(scope: ExactScope | undefined, storedId: string, receivedId: unknown) {
  if (scope && receivedId !== storedId) {
    throw new Error('Scoped fallback did not return the requested transcript')
  }
}

export function resumedTranscriptProvenance(
  storedSessionId: string,
  exactScope: ExactScope | undefined,
  restScope: TranscriptProvenanceScope,
  stored: SessionInfo | undefined,
  prefetchApplied: boolean,
  prefetchMatchesResumedSession: boolean
) {
  if (exactScope) {
    return createPersistedDisplayTranscriptProvenance({
      coverage: 'gateway-snapshot',
      lineageRootId: null,
      scope: exactScope,
      storedSessionId
    })
  }

  if (prefetchApplied && prefetchMatchesResumedSession && stored) {
    return createPersistedDisplayTranscriptProvenance({
      lineageRootId: stored._lineage_root_id ?? null,
      scope: restScope,
      storedSessionId
    })
  }

  return undefined
}
