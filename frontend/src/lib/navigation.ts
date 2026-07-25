import type { LucideIcon } from 'lucide-react'
import {
  LayoutDashboard,
  ScanSearch,
  History,
  FileText,
  BarChart3,
  Bell,
  Boxes,
  Camera,
  Users,
  Settings,
} from 'lucide-react'

import type { UserRole } from '@/lib/schemas/api'
import { roleRank } from '@/lib/auth/dev-auth'

export type AppRouteId =
  | 'dashboard'
  | 'inspect'
  | 'history'
  | 'reports'
  | 'analytics'
  | 'alerts'
  | 'product-lines'
  | 'cameras'
  | 'users'
  | 'settings'

export type NavItem = {
  id: AppRouteId
  label: string
  href: string
  icon: LucideIcon
  minRole: UserRole
  /** When true, item is visible but de-emphasized (e.g. Analytics for Operator). */
  deemphasizedFor?: UserRole[]
}

export const NAV_ITEMS: NavItem[] = [
  {
    id: 'dashboard',
    label: 'Dashboard',
    href: '/dashboard',
    icon: LayoutDashboard,
    minRole: 'operator',
  },
  {
    id: 'inspect',
    label: 'Inspect',
    href: '/inspect',
    icon: ScanSearch,
    minRole: 'operator',
  },
  {
    id: 'history',
    label: 'History',
    href: '/history',
    icon: History,
    minRole: 'operator',
  },
  {
    id: 'reports',
    label: 'Reports',
    href: '/reports',
    icon: FileText,
    minRole: 'quality_engineer',
  },
  {
    id: 'analytics',
    label: 'Analytics',
    href: '/analytics',
    icon: BarChart3,
    minRole: 'operator',
    deemphasizedFor: ['operator'],
  },
  {
    id: 'alerts',
    label: 'Alerts',
    href: '/alerts',
    icon: Bell,
    minRole: 'quality_engineer',
  },
  {
    id: 'product-lines',
    label: 'Product Lines',
    href: '/product-lines',
    icon: Boxes,
    minRole: 'quality_engineer',
  },
  {
    id: 'cameras',
    label: 'Cameras / Stations',
    href: '/cameras',
    icon: Camera,
    minRole: 'manager',
  },
  {
    id: 'users',
    label: 'Users',
    href: '/users',
    icon: Users,
    minRole: 'manager',
  },
  {
    id: 'settings',
    label: 'Settings',
    href: '/settings',
    icon: Settings,
    minRole: 'operator',
  },
]

export function navItemsForRole(role: UserRole): NavItem[] {
  const rank = roleRank(role)
  return NAV_ITEMS.filter((item) => rank >= roleRank(item.minRole))
}

export function canAccessRoute(
  role: UserRole,
  routeId: AppRouteId,
): boolean {
  const item = NAV_ITEMS.find((entry) => entry.id === routeId)
  if (!item) return false

  return roleRank(role) >= roleRank(item.minRole)
}

export const ROUTE_LABELS: Record<AppRouteId, string> = {
  dashboard: 'Dashboard',
  inspect: 'Inspect',
  history: 'History',
  reports: 'Reports',
  analytics: 'Analytics',
  alerts: 'Alerts',
  'product-lines': 'Product Lines',
  cameras: 'Cameras / Stations',
  users: 'Users',
  settings: 'Settings',
}