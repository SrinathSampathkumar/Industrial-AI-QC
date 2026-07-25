import { Link, useLocation } from 'react-router-dom'
import { ChevronRight } from 'lucide-react'
import { ROUTE_LABELS, type AppRouteId } from '@/lib/navigation'

function segmentToRouteId(segment: string): AppRouteId | null {
  const normalized = segment.toLowerCase()
  if (normalized in ROUTE_LABELS) {
    return normalized as AppRouteId
  }
  return null
}

export function Breadcrumbs() {
  const location = useLocation()
  const parts = location.pathname.split('/').filter(Boolean)

  if (parts.length === 0) return null

  const crumbs = parts.map((part, index) => {
    const href = `/${parts.slice(0, index + 1).join('/')}`
    const routeId = segmentToRouteId(part)
    const label = routeId ? ROUTE_LABELS[routeId] : decodeURIComponent(part)
    return { href, label, isLast: index === parts.length - 1 }
  })

  return (
    <nav aria-label="Breadcrumb" className="px-6 py-3 text-sm text-ink-secondary">
      <ol className="flex flex-wrap items-center gap-1">
        {crumbs.map((crumb) => (
          <li key={crumb.href} className="flex items-center gap-1">
            {crumb.isLast ? (
              <span className="font-medium text-ink-primary">{crumb.label}</span>
            ) : (
              <Link
                to={crumb.href}
                className="hover:text-ink-primary hover:underline"
              >
                {crumb.label}
              </Link>
            )}
            {!crumb.isLast && (
              <ChevronRight className="h-3.5 w-3.5 opacity-60" aria-hidden />
            )}
          </li>
        ))}
      </ol>
    </nav>
  )
}
