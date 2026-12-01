import { Link } from 'react-router-dom'
import { useMemo } from 'react'
import { Bell, Search, Menu } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { ProductLineSwitcher } from '@/components/layout/ProductLineSwitcher'
import { useCurrentUser, useLogout } from '@/hooks/use-auth'
import { useHealthQuery } from '@/hooks/use-system'
import { deriveSystemStatus } from '@/lib/status-helpers'
import { formatRoleLabel } from '@/lib/utils'
import { applyThemeClass, useThemeStore, type ThemeMode } from '@/store/theme-store'
import { useSettingsStore } from '@/store/settings'

export function TopNav({ onMobileMenuClick }: { onMobileMenuClick?: () => void }) {
  const user = useCurrentUser()
  const logout = useLogout()
  const { data: health, isLoading: isHealthLoading, isError: isHealthError } = useHealthQuery()
  const mode = useThemeStore((s) => s.mode)
  const setMode = useThemeStore((s) => s.setMode)
  const updateSettings = useSettingsStore((s) => s.updateSettings)
  const sysStatus = deriveSystemStatus(health, {
    isLoading: isHealthLoading,
    isError: isHealthError,
  })

  const initials = useMemo(() => {
    if (!user?.name) return '?'
    return user.name
      .split(' ')
      .map((part) => part[0])
      .join('')
      .slice(0, 2)
      .toUpperCase()
  }, [user?.name])

  const setTheme = (next: ThemeMode) => {
    setMode(next)
    applyThemeClass(next)
    updateSettings({ theme: next })
  }

  return (
    <header className="flex h-14 items-center gap-3 border-b border-line-border bg-surface-card px-4">
      <Button
        variant="ghost"
        size="icon"
        className="md:hidden"
        onClick={onMobileMenuClick}
      >
        <Menu className="h-5 w-5" />
      </Button>

      <div className="relative hidden min-w-0 flex-1 md:block md:max-w-md">
        <button
          className="flex w-full items-center gap-2 rounded-md border border-line-border bg-surface-base px-3 py-1.5 text-sm text-ink-secondary transition-colors hover:border-ink-secondary/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial"
          onClick={() => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', metaKey: true }))}
        >
          <Search className="h-4 w-4" aria-hidden />
          <span className="flex-1 text-left">Search commands or jump to...</span>
          <kbd className="hidden sm:inline-block rounded bg-surface-card px-1.5 font-mono text-[10px] font-medium border border-line-border">
            Ctrl K
          </kbd>
        </button>
      </div>

      <div className="ml-auto flex items-center gap-2">
        <ProductLineSwitcher />

        <Badge variant={sysStatus.apiBadgeVariant} title={sysStatus.statusExplanation}>
          {sysStatus.apiBadgeLabel}
        </Badge>

        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label="Notifications (coming in Phase 5)"
          disabled
        >
          <Bell className="h-4 w-4" />
        </Button>

        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              className="rounded-full outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial"
              aria-label="Open profile menu"
            >
              <Avatar>
                <AvatarFallback>{initials}</AvatarFallback>
              </Avatar>
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-56">
            {user && (
              <>
                <DropdownMenuLabel>
                  <div className="font-medium text-ink-primary">{user.name}</div>
                  <div className="font-normal text-ink-secondary">{user.email}</div>
                  <Badge variant="role" className="mt-2">
                    {formatRoleLabel(user.role)}
                  </Badge>
                  {user.assignedStation && (
                    <div className="mt-2 font-normal text-ink-secondary">
                      {user.assignedStation}
                    </div>
                  )}
                </DropdownMenuLabel>
                <DropdownMenuSeparator />
              </>
            )}
            <DropdownMenuLabel>Appearance</DropdownMenuLabel>
            <DropdownMenuItem onClick={() => setTheme('light')}>
              Light {mode === 'light' ? '✓' : ''}
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => setTheme('dark')}>
              Dark {mode === 'dark' ? '✓' : ''}
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => setTheme('system')}>
              System {mode === 'system' ? '✓' : ''}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem asChild>
              <Link to="/settings">Settings</Link>
            </DropdownMenuItem>
            <DropdownMenuItem
              onClick={() => {
                logout()
                window.location.assign('/login')
              }}
            >
              Log out
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </header>
  )
}
