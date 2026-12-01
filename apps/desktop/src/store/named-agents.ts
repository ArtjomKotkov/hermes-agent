import type { NamedAgentList, NamedAgentShow } from '@hermes/shared'
import { atom } from 'nanostores'

interface NamedAgentView {
  error?: string
  listing: NamedAgentList | null
  loading?: boolean
  read: (name: string) => Promise<NamedAgentShow>
  selected: NamedAgentShow | null
}

export const $namedAgentView = atom<NamedAgentView | null>(null)

export async function showNamedAgent(view: NamedAgentView, name: string): Promise<void> {
  const pending = { ...view, error: undefined, loading: true, selected: null }
  $namedAgentView.set(pending)

  try {
    const selected = await view.read(name)

    if ($namedAgentView.get() === pending) {$namedAgentView.set({ ...pending, loading: false, selected })}
  } catch (err) {
    if ($namedAgentView.get() === pending) {
      $namedAgentView.set({ ...pending, loading: false, error: err instanceof Error ? err.message : String(err) })
    }
  }
}
