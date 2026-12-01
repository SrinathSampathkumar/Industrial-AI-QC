import * as React from 'react'
import { useNavigate } from 'react-router-dom'
import { Dialog, DialogContent } from '@/components/ui/dialog'
import { Search, LayoutDashboard, History, FileText, Activity, Settings, Scan, Moon, Sun } from 'lucide-react'
import { useThemeStore, applyThemeClass } from '@/store/theme-store'
import { useSettingsStore } from '@/store/settings'

export function CommandPalette() {
  const [open, setOpen] = React.useState(false)
  const [query, setQuery] = React.useState('')
  const navigate = useNavigate()
  const { mode, setMode } = useThemeStore()
  const updateSettings = useSettingsStore((s) => s.updateSettings)

  React.useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.key === 'k' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        setOpen((open) => !open)
      }
    }
    document.addEventListener('keydown', down)
    return () => document.removeEventListener('keydown', down)
  }, [])

  const runCommand = (command: () => void) => {
    setOpen(false)
    command()
  }

  const toggleTheme = () => {
    const nextMode = mode === 'dark' ? 'light' : 'dark'
    setMode(nextMode)
    applyThemeClass(nextMode)
    updateSettings({ theme: nextMode })
  }

  const actions = [
    { name: 'Dashboard', icon: LayoutDashboard, onSelect: () => navigate('/') },
    { name: 'Manual Inspection', icon: Scan, onSelect: () => navigate('/inspect') },
    { name: 'History', icon: History, onSelect: () => navigate('/history') },
    { name: 'Reports', icon: FileText, onSelect: () => navigate('/reports') },
    { name: 'Analytics', icon: Activity, onSelect: () => navigate('/analytics') },
    { name: 'Settings', icon: Settings, onSelect: () => navigate('/settings') },
    { name: 'Toggle Theme', icon: mode === 'dark' ? Sun : Moon, onSelect: toggleTheme },
  ]

  const filteredActions = actions.filter((action) => 
    action.name.toLowerCase().includes(query.toLowerCase())
  )

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="p-0 overflow-hidden shadow-2xl max-w-2xl sm:rounded-xl border-line-border top-[20%] translate-y-0">
        <div className="flex items-center border-b border-line-border px-3">
          <Search className="h-5 w-5 text-ink-secondary mr-2 shrink-0" />
          <input
            className="flex h-14 w-full bg-transparent py-3 text-sm outline-none placeholder:text-ink-secondary disabled:cursor-not-allowed disabled:opacity-50"
            placeholder="Search commands or jump to..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
          />
        </div>
        <div className="max-h-[300px] overflow-y-auto p-2 space-y-1">
          {filteredActions.length === 0 ? (
            <div className="py-6 text-center text-sm text-ink-secondary">
              No results found.
            </div>
          ) : (
            filteredActions.map((action) => (
              <button
                key={action.name}
                onClick={() => runCommand(action.onSelect)}
                className="flex w-full items-center gap-3 rounded-md px-3 py-2 text-sm text-ink-primary hover:bg-surface-base hover:text-brand-primary focus:bg-surface-base focus:text-brand-primary focus:outline-none transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-inset"
              >
                <action.icon className="h-4 w-4 text-ink-secondary" />
                <span>{action.name}</span>
              </button>
            ))
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}
