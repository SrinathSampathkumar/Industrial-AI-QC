import { useState, useEffect } from 'react'
import { Save, RotateCcw, User as UserIcon, Server, Settings as SettingsIcon, Monitor, Activity, AlertTriangle } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'

import { useSettingsStore, type AppSettings } from '@/store/settings'
import { useThemeStore, applyThemeClass } from '@/store/theme-store'
import { useSessionStore } from '@/store/session-store'
import { useHealthQuery, useCategoriesQuery, useModelsQuery } from '@/hooks/use-system'
import { deriveSystemStatus } from '@/lib/status-helpers'
import { formatCategoryName } from '@/lib/utils'

export function SettingsPage() {
  const { settings, updateSettings, resetDefaults } = useSettingsStore()
  const themeMode = useThemeStore((s) => s.mode)
  const setThemeMode = useThemeStore((s) => s.setMode)
  const { user } = useSessionStore()

  const { data: healthData, isLoading: isLoadingHealth, isError: isHealthError } = useHealthQuery()
  const { data: categoriesData, isLoading: isLoadingCategories } = useCategoriesQuery()
  const { data: modelsData } = useModelsQuery()

  const sysStatus = deriveSystemStatus(healthData, {
    isLoading: isLoadingHealth,
    isError: isHealthError,
  })

  const [localSettings, setLocalSettings] = useState<AppSettings>({
    ...settings,
    theme: themeMode,
  })
  const [isSaved, setIsSaved] = useState(false)

  useEffect(() => {
    setLocalSettings((prev) => ({
      ...settings,
      theme: themeMode,
      refreshInterval: prev.refreshInterval ?? settings.refreshInterval,
    }))
  }, [settings, themeMode])

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []
  const availableCategoriesCount = categoriesData ? categoriesData.total : 0
  const demoYoloCount = modelsData?.yolo_models.filter((m) => m.available_for_demo || m.clean_research_eligible).length ?? 0

  const handleSave = () => {
    updateSettings(localSettings)
    setThemeMode(localSettings.theme)
    applyThemeClass(localSettings.theme)
    setIsSaved(true)
    setTimeout(() => setIsSaved(false), 3000)
  }

  const handleReset = () => {
    resetDefaults()
    setThemeMode('dark')
    applyThemeClass('dark')
  }

  return (
    <div className="space-y-6 max-w-5xl pb-10">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Configure application preferences, inspection defaults, and inspect live backend readiness.
        </p>
      </div>

      <div className="flex flex-wrap gap-3 mb-6">
        <Button onClick={handleSave} className="gap-2">
          <Save className="h-4 w-4" />
          {isSaved ? 'Saved!' : 'Save Settings'}
        </Button>
        <Button variant="secondary" onClick={handleReset} className="gap-2 text-status-warning">
          <RotateCcw className="h-4 w-4" />
          Reset Defaults
        </Button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Monitor className="h-5 w-5 text-ink-secondary" />
              <CardTitle>Application</CardTitle>
            </div>
            <CardDescription>UI and general application preferences.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-3">
              <label htmlFor="settings-theme-select" className="text-sm font-medium block">
                Theme
              </label>
              <select
                id="settings-theme-select"
                className="w-full h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:border-accent-industrial"
                value={localSettings.theme}
                onChange={(e) => {
                  const nextTheme = e.target.value as AppSettings['theme']
                  setLocalSettings({ ...localSettings, theme: nextTheme })
                }}
              >
                <option value="dark">Dark Theme</option>
                <option value="light">Light Theme</option>
                <option value="system">System Default</option>
              </select>
            </div>

            <div className="flex items-center justify-between">
              <div>
                <label className="text-sm font-medium">Compact Mode</label>
                <p className="text-xs text-ink-secondary">Reduce padding in tables and lists.</p>
              </div>
              <input
                type="checkbox"
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base"
                checked={localSettings.compactMode}
                onChange={(e) => setLocalSettings({ ...localSettings, compactMode: e.target.checked })}
              />
            </div>

            <div className="flex items-center justify-between border-t border-line-border pt-4">
              <div>
                <label className="text-sm font-medium">Auto Refresh</label>
                <p className="text-xs text-ink-secondary">Automatically refresh dashboard status.</p>
              </div>
              <input
                type="checkbox"
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base"
                checked={localSettings.autoRefresh}
                onChange={(e) => setLocalSettings({ ...localSettings, autoRefresh: e.target.checked })}
              />
            </div>

            {localSettings.autoRefresh && (
              <div className="space-y-3 pl-4 border-l-2 border-line-border">
                <label className="text-sm font-medium">Refresh Interval (seconds)</label>
                <Input
                  type="number"
                  min={5}
                  max={300}
                  className="bg-surface-base"
                  value={localSettings.refreshInterval}
                  onChange={(e) => setLocalSettings({ ...localSettings, refreshInterval: parseInt(e.target.value, 10) || 30 })}
                />
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <SettingsIcon className="h-5 w-5 text-ink-secondary" />
              <CardTitle>Inspection</CardTitle>
            </div>
            <CardDescription>Default parameters for AI inference.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-3">
              <label className="text-sm font-medium block">Default Product Category</label>
              <select
                className="w-full h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:border-accent-industrial"
                value={localSettings.defaultCategory}
                onChange={(e) => setLocalSettings({ ...localSettings, defaultCategory: e.target.value })}
              >
                <option value="">-- Select Category --</option>
                {categories.map((c) => (
                  <option key={c} value={c}>{formatCategoryName(c)}</option>
                ))}
              </select>
            </div>

            <div className="flex items-center justify-between border-t border-line-border pt-4">
              <div>
                <label className="text-sm font-medium">Enable Anomaly Map Visualization</label>
                <p className="text-xs text-ink-secondary">Display image-level PatchCore anomaly maps when returned.</p>
              </div>
              <input
                type="checkbox"
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base"
                checked={localSettings.enableHeatmap}
                onChange={(e) => setLocalSettings({ ...localSettings, enableHeatmap: e.target.checked })}
              />
            </div>

            <div className="space-y-3 border-t border-line-border pt-4">
              <div className="flex justify-between items-center">
                <label className="text-sm font-medium">Confidence Warning Reference</label>
                <span className="text-xs font-bold bg-surface-subtle px-2 py-1 rounded">
                  {(localSettings.confidenceThreshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min="0.5"
                max="1.0"
                step="0.05"
                className="w-full accent-accent-industrial"
                value={localSettings.confidenceThreshold}
                onChange={(e) => setLocalSettings({ ...localSettings, confidenceThreshold: parseFloat(e.target.value) })}
              />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <UserIcon className="h-5 w-5 text-ink-secondary" />
              <CardTitle>User Profile</CardTitle>
            </div>
            <CardDescription>Current local demo authentication session (not production auth).</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">Username</span>
                <span className="text-sm font-medium">{user?.name || 'N/A'}</span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">Email</span>
                <span className="text-sm font-medium">{user?.email || 'N/A'}</span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">Role</span>
                <span className="text-sm font-medium uppercase">{user?.role || 'N/A'}</span>
              </div>
              <div className="grid grid-cols-2">
                <span className="text-sm text-ink-secondary">Auth Mode</span>
                <Badge variant="warning" className="w-fit">Dev LocalStorage</Badge>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Server className="h-5 w-5 text-ink-secondary" />
              <CardTitle>System Information</CardTitle>
            </div>
            <CardDescription>Live FastAPI runtime, model readiness, and GPU telemetry.</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-3 text-sm">
              <div className="grid grid-cols-2 border-b border-line-border pb-2.5">
                <span className="text-ink-secondary">API Status</span>
                {isLoadingHealth ? (
                  <Skeleton className="h-5 w-20" />
                ) : sysStatus.pipelineReady ? (
                  <div className="flex items-center gap-2 font-medium text-status-pass">
                    <Activity className="h-4 w-4" /> Healthy ({healthData?.runtime_mode})
                  </div>
                ) : sysStatus.backendReachable ? (
                  <div className="flex items-center gap-2 font-medium text-status-warning">
                    <AlertTriangle className="h-4 w-4" /> {sysStatus.apiBadgeLabel}
                  </div>
                ) : (
                  <div className="flex items-center gap-2 font-medium text-status-fail">
                    <AlertTriangle className="h-4 w-4" /> Offline
                  </div>
                )}
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-2.5">
                <span className="text-ink-secondary">PatchCore Categories</span>
                <span className="font-medium">
                  {isLoadingCategories ? <Skeleton className="h-5 w-16" /> : `${availableCategoriesCount} / ${categoriesData?.allTotal ?? 15} Ready`}
                </span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-2.5">
                <span className="text-ink-secondary">YOLO Models Ready</span>
                <span className="font-medium">{sysStatus.yoloReady ? `${demoYoloCount || 'Yes'} (${healthData?.runtime_mode})` : 'Unavailable'}</span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-2.5">
                <span className="text-ink-secondary">GPU Inference</span>
                <span className="font-medium">{sysStatus.gpuLabel}</span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-2.5">
                <span className="text-ink-secondary">Backend Version</span>
                <span className="font-medium">{isLoadingHealth ? <Skeleton className="h-5 w-16" /> : healthData?.version || 'Unavailable'}</span>
              </div>
              <p className="text-xs text-ink-secondary pt-1">{sysStatus.statusExplanation}</p>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
