import { NavLink } from 'react-router-dom'
import { PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn, formatRoleLabel } from '@/lib/utils'
import { navItemsForRole } from '@/lib/navigation'
import { useCurrentUser } from '@/hooks/use-auth'

type SidebarProps = {
  collapsed: boolean
  onToggle: () => void
}

export function Sidebar({ collapsed, onToggle }: SidebarProps) {
  const user = useCurrentUser()
  const items = user ? navItemsForRole(user.role) : []

  return (
    <aside
      className={cn(
        'flex h-full flex-col border-r border-line-border bg-surface-card transition-[width] duration-200',
        collapsed ? 'w-[4.5rem]' : 'w-64',
      )}
    >
      <div className="flex h-14 items-center justify-between border-b border-line-border px-3">
        {!collapsed && (
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold">Industrial AI QC</p>
            <p className="truncate text-xs text-ink-secondary">Quality platform</p>
          </div>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          onClick={onToggle}
        >
          {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
        </Button>
      </div>

      <nav className="flex-1 space-y-1 p-2" aria-label="Primary">
        {items.map((item) => {
          const Icon = item.icon
          const deemphasized =
            user && item.deemphasizedFor?.includes(user.role)
          return (
            <NavLink
              key={item.id}
              to={item.href}
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-3 rounded-[var(--radius-md)] px-3 py-2 text-sm transition-colors',
                  deemphasized && 'opacity-60',
                  isActive
                    ? 'bg-accent-industrial/10 text-accent-industrial'
                    : 'text-ink-primary hover:bg-surface-base',
                )
              }
              title={collapsed ? item.label : undefined}
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </NavLink>
          )
        })}
      </nav>

      {user && !collapsed && (
        <div className="border-t border-line-border p-4 text-xs text-ink-secondary">
          Signed in as{' '}
          <span className="font-medium text-ink-primary">{user.name}</span>
          <div>{formatRoleLabel(user.role)}</div>
        </div>
      )}
    </aside>
  )
}
