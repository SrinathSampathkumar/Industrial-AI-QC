import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const badgeVariants = cva(
  'inline-flex items-center rounded-[var(--radius-sm)] border px-2 py-0.5 text-xs font-medium',
  {
    variants: {
      variant: {
        default:
          'border-line-border bg-surface-base text-ink-primary',
        role: 'border-accent-industrial/30 bg-accent-industrial/10 text-accent-industrial',
        pass: 'border-status-pass/30 bg-status-pass/10 text-status-pass',
        fail: 'border-status-fail/30 bg-status-fail/10 text-status-fail',
        warning:
          'border-status-warning/30 bg-status-warning/10 text-status-warning',
      },
    },
    defaultVariants: {
      variant: 'default',
    },
  },
)

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <div className={cn(badgeVariants({ variant }), className)} {...props} />
  )
}
