import * as React from "react"
import type { LucideIcon } from "lucide-react"

export interface EmptyStateProps {
  icon: LucideIcon
  title: string
  description: string
  action?: React.ReactNode
  className?: string
}

export function EmptyState({ icon: Icon, title, description, action, className = "h-[400px]" }: EmptyStateProps) {
  return (
    <div className={`flex shrink-0 items-center justify-center rounded-md border border-dashed border-line-border bg-surface-subtle ${className}`}>
      <div className="mx-auto flex max-w-[420px] flex-col items-center justify-center text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-surface-base mb-4">
          <Icon className="h-6 w-6 text-ink-secondary" aria-hidden="true" />
        </div>
        <h3 className="text-lg font-semibold">{title}</h3>
        <p className="mb-4 mt-2 text-sm text-ink-secondary">
          {description}
        </p>
        {action}
      </div>
    </div>
  )
}
