import * as React from 'react'
import { cn } from '@/lib/utils'

export const Input = React.forwardRef<
  HTMLInputElement,
  React.InputHTMLAttributes<HTMLInputElement>
>(({ className, type, ...props }, ref) => (
  <input
    type={type}
    className={cn(
      'flex h-9 w-full rounded-[var(--radius-md)] border border-line-border bg-surface-card px-3 py-1 text-sm text-ink-primary shadow-sm transition-colors placeholder:text-ink-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:border-accent-industrial disabled:cursor-not-allowed disabled:opacity-50',
      className,
    )}
    ref={ref}
    {...props}
  />
))
Input.displayName = 'Input'
