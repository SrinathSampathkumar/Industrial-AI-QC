
import { AlertTriangle, RefreshCw } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { NormalizedApiError } from "@/lib/schemas/api"

export interface ErrorStateProps {
  title?: string
  description?: string
  error?: NormalizedApiError | Error | null
  retry?: () => void
  className?: string
}

export function ErrorState({ title = "Something went wrong", description, error, retry, className = "h-[400px]" }: ErrorStateProps) {
  let finalDescription = description

  if (!description && error) {
    if ('kind' in error) {
      if (error.kind === 'network') {
        finalDescription = "Backend is currently offline or unreachable."
      } else if (error.kind === 'server') {
        finalDescription = "The server encountered an error while processing the request."
      } else {
        finalDescription = error.message
      }
    } else {
      finalDescription = error.message
    }
  }

  return (
    <div className={`flex shrink-0 items-center justify-center rounded-md border border-dashed border-status-fail/30 bg-status-fail/5 ${className}`}>
      <div className="mx-auto flex max-w-[420px] flex-col items-center justify-center text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-status-fail/10 mb-4">
          <AlertTriangle className="h-6 w-6 text-status-fail" aria-hidden="true" />
        </div>
        <h3 className="text-lg font-semibold text-status-fail">{title}</h3>
        <p className="mb-4 mt-2 text-sm text-ink-secondary">
          {finalDescription || "An unexpected error occurred."}
        </p>
        {retry && (
          <Button variant="secondary" onClick={retry} className="gap-2">
            <RefreshCw className="h-4 w-4" />
            Try Again
          </Button>
        )}
      </div>
    </div>
  )
}
