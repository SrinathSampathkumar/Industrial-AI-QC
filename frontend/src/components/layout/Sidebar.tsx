import { NavLink } from 'react-router-dom'
import { PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn, formatRoleLabel } from '@/lib/utils'
import { navItemsForRole } from '@/lib/navigation'
import { useCurrentUser } from '@/hooks/use-auth'

type SidebarProps = {
  collapsed: boolean
  onToggle: () => void
  mobileOpen?: boolean
  onMobileClose?: () => void
}

export function Sidebar({ collapsed, onToggle, mobileOpen, onMobileClose }: SidebarProps) {
  const user = useCurrentUser()
  const items = user ? navItemsForRole(user.role) : []

  return (
    <>
      {/* Mobile Backdrop */}
      {mobileOpen && (
        <div 
          className="fixed inset-0 bg-black/50 z-40 md:hidden" 
          onClick={onMobileClose}
        />
      )}
      
      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-50 flex h-full flex-col border-r border-line-border bg-surface-card transition-all duration-200 md:static md:translate-x-0',
          collapsed ? 'md:w-[4.5rem]' : 'md:w-64',
          mobileOpen ? 'translate-x-0 w-64' : '-translate-x-full w-64'
        )}
      >
      <div className="flex h-14 items-center justify-between border-b border-line-border px-3">
        {(!collapsed || mobileOpen) && (
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold">Industrial AI QC</p>
            <p className="truncate text-xs text-ink-secondary">Quality platform</p>
          </div>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="hidden md:inline-flex"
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
              onClick={() => onMobileClose?.()}
              className={({ isActive }) =>
                cn(
                  'relative flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-all duration-200',
                  deemphasized && 'opacity-60 hover:opacity-100',
                  isActive
                    ? 'bg-surface-base font-medium text-ink-primary shadow-sm ring-1 ring-line-border/50 before:absolute before:left-0 before:top-1/2 before:h-1/2 before:w-[3px] before:-translate-y-1/2 before:rounded-r-full before:bg-accent-industrial'
                    : 'text-ink-secondary hover:bg-surface-base hover:text-ink-primary',
                )
              }
              title={collapsed ? item.label : undefined}
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden />
              {(!collapsed || mobileOpen) && <span className="truncate">{item.label}</span>}
            </NavLink>
          )
        })}
      </nav>

      {user && (!collapsed || mobileOpen) && (
        <div className="border-t border-line-border p-4 text-xs text-ink-secondary">
          Signed in as{' '}
          <span className="font-medium text-ink-primary">{user.name}</span>
          <div>{formatRoleLabel(user.role)}</div>
        </div>
      )}
    </aside>
    </>
  )
}
