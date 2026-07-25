import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { useCurrentUser } from '@/hooks/use-auth'
import { formatRoleLabel } from '@/lib/utils'

const ROLE_COPY: Record<string, { title: string; description: string }> = {
  operator: {
    title: 'Operator home (Phase 2)',
    description:
      'The dominant Start Inspection action and today’s pass/fail counts will appear here.',
  },
  quality_engineer: {
    title: 'Quality Engineer home (Phase 2)',
    description:
      'Review queue, flagged inspections, and defect breakdown widgets will connect here.',
  },
  supervisor: {
    title: 'Supervisor home (Phase 2)',
    description:
      'Live station grid and shift pass rate will surface in this view.',
  },
  manager: {
    title: 'Manager home (Phase 2)',
    description:
      'Trend charts, cross-line comparison, and executive reporting land in Phase 2.',
  },
  admin: {
    title: 'Administration overview (Phase 2)',
    description:
      'Operational summaries and shortcuts to user and line configuration will appear here.',
  },
}

export function DashboardPage() {
  const user = useCurrentUser()
  const copy = user ? ROLE_COPY[user.role] ?? ROLE_COPY.operator : ROLE_COPY.operator

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Dashboard</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          {user
            ? `Signed in as ${formatRoleLabel(user.role)}.`
            : 'Loading your workspace…'}
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>{copy.title}</CardTitle>
          <CardDescription>{copy.description}</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-4 md:grid-cols-3">
            <Skeleton className="h-24" />
            <Skeleton className="h-24" />
            <Skeleton className="h-24" />
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
