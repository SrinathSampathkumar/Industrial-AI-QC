import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { useCurrentUser } from '@/hooks/use-auth'
import {
  canAccessRoute,
  ROUTE_LABELS,
  type AppRouteId,
} from '@/lib/navigation'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'

type RoleRouteProps = {
  routeId: AppRouteId
  children: ReactNode
}

export function RoleRoute({ routeId, children }: RoleRouteProps) {
  const user = useCurrentUser()
  if (!user) return null

  if (!canAccessRoute(user.role, routeId)) {
    return (
      <Card className="max-w-lg">
        <CardHeader>
          <CardTitle>Access restricted</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4 text-sm text-ink-secondary">
          <p>
            Your role does not include access to{' '}
            <span className="font-medium text-ink-primary">
              {ROUTE_LABELS[routeId]}
            </span>
            .
          </p>
          <Button asChild>
            <Link to="/dashboard">Back to dashboard</Link>
          </Button>
        </CardContent>
      </Card>
    )
  }

  return <>{children}</>
}
