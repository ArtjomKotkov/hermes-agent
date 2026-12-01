import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { $namedAgentView, showNamedAgent } from '@/store/named-agents'

export function NamedAgentDialog() {
  const view = useStore($namedAgentView)

  if (!view) {return null}

  const { error, listing, loading, selected } = view

  return (
    <Dialog onOpenChange={open => { if (!open) {$namedAgentView.set(null)} }} open>
      <DialogContent bodyClassName="max-h-[80dvh] overflow-y-auto" className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{selected?.name ?? 'Named agent definitions'}</DialogTitle>
          <DialogDescription>{selected?.description ?? 'Markdown definitions available to this chat. Opening one does not start an agent.'}</DialogDescription>
        </DialogHeader>
        {error && <p className="break-words text-sm text-destructive" role="alert">{error}</p>}
        {(loading || (!error && !listing && !selected)) && <p role="status">Loading…</p>}
        {selected ? (
          <div className="min-w-0 space-y-2">
            {listing && <Button onClick={() => $namedAgentView.set({ ...view, selected: null })} variant="outline">Back to definitions</Button>}
            <p className="break-all text-xs text-muted-foreground">{selected.source} · {selected.path}</p>
            <p className="break-all text-xs text-muted-foreground">SHA-256 {selected.fingerprint}</p>
            {selected.ignored_fields.length > 0 && <p className="break-all text-xs text-muted-foreground">Ignored fields: {selected.ignored_fields.join(', ')}</p>}
            <pre className="whitespace-pre-wrap break-words rounded-md border bg-muted p-3 text-xs">{selected.raw}</pre>
          </div>
        ) : listing && (
          <div className="min-w-0 space-y-2">
            {!listing.definitions.length && <p>No named agents available.</p>}
            {listing.definitions.map(entry => (
              <div className="min-w-0 space-y-1 rounded-md border p-2" key={`${entry.source}:${entry.path}`}>
                {entry.shadowed ? <p className="px-2 text-sm">{entry.name} (shadowed)</p> : (
                  <Button disabled={loading} onClick={() => void showNamedAgent(view, entry.name)} size="sm" variant="ghost">{entry.name}</Button>
                )}
                <p className="break-words px-2 text-sm">{entry.description}</p>
                <p className="break-all px-2 text-xs text-muted-foreground">{entry.source} · {entry.path}</p>
              </div>
            ))}
            {listing.issues.map(issue => <p className="break-words text-xs text-destructive" key={issue.path}>{issue.path}: {issue.message}</p>)}
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}
