import { type ThreadMessage, useAuiState } from '@assistant-ui/react'
import { type ReactNode, useMemo } from 'react'

export interface TimedThreadEntry {
  key: string
  sentAt: number
  card: ReactNode
}

export const noTimedEntries: readonly TimedThreadEntry[] = []

// Hydration folds tool/reasoning rows into the answer and preserves the
// timestamp on its text parts. Anchor to the answer, not its first tool call.
export function transcriptEntryTime(message: ThreadMessage): number {
  if (message.role === 'assistant') {
    for (let index = message.content.length - 1; index >= 0; index--) {
      const part = message.content[index]!

      if (
        part.type === 'text' &&
        part.text.trim() &&
        'timestamp' in part &&
        typeof part.timestamp === 'number' &&
        Number.isFinite(part.timestamp) &&
        part.timestamp > 0
      ) {
        return part.timestamp * 1_000
      }
    }
  }

  return message.createdAt?.getTime() ?? NaN
}

export function TimedThreadCards({ entries }: { entries?: readonly TimedThreadEntry[] }) {
  if (!entries?.length) {
    return null
  }

  return (
    <div className="flex min-w-0 flex-col gap-2 pb-(--conversation-turn-gap)">
      {entries.map(entry => (
        <div key={entry.key}>{entry.card}</div>
      ))}
    </div>
  )
}

// Keep transcript order (including tool/response grouping) authoritative.
// On an exact tie, put delivered mail after the transcript row.
export function timedEntriesBefore(entries: readonly TimedThreadEntry[], times: readonly number[]) {
  const result = new Map<number, TimedThreadEntry[]>()
  let index = 0

  const sortTime = (entry: TimedThreadEntry) => (Number.isFinite(entry.sentAt) ? entry.sentAt : Infinity)

  for (const entry of [...entries].sort((a, b) => sortTime(a) - sortTime(b))) {
    while (index < times.length && !(entry.sentAt < times[index]!)) {
      index++
    }

    const slot = result.get(index)

    if (slot) {
      slot.push(entry)
    } else {
      result.set(index, [entry])
    }
  }

  return result
}

export function useThreadTimedEntries(linkedEntries: readonly TimedThreadEntry[], olderAvailable: boolean) {
  const timeSignature = useAuiState(s =>
    linkedEntries.length ? s.thread.messages.map(transcriptEntryTime).join(',') : ''
  )

  const transcriptTimes = useMemo(() => timeSignature ? timeSignature.split(',').map(Number) : [], [timeSignature])

  return useMemo(() => {
    const placements = timedEntriesBefore(
      olderAvailable && transcriptTimes.length
        ? linkedEntries.filter(entry => !(entry.sentAt < transcriptTimes[0]!))
        : linkedEntries,
      transcriptTimes
    )

    return { entriesBefore: placements, tail: placements.get(transcriptTimes.length) }
  }, [linkedEntries, olderAvailable, transcriptTimes])
}

export function TimedThreadTail({ entries, historical, status }: {
  entries?: readonly TimedThreadEntry[]
  historical: boolean
  status?: ReactNode
}) {
  return historical ? null : <><TimedThreadCards entries={entries} />{status}</>
}
