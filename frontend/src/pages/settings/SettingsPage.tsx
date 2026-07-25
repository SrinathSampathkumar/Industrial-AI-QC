import { useState, useEffect } from 'react'
import { Save, RotateCcw, User as UserIcon, Server, Settings as SettingsIcon, Monitor, Activity, AlertTriangle } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'

import { useSettingsStore, type AppSettings } from '@/store/settings'
import { useSessionStore } from '@/store/session-store'
import { useHealthQuery, useCategoriesQuery } from '@/hooks/use-system'

export function SettingsPage() {
  const { settings, updateSettings, resetDefaults } = useSettingsStore()
  const { user } = useSessionStore()
  
  const { data: healthData, isLoading: isLoadingHealth } = useHealthQuery()
  const { data: categoriesData, isLoading: isLoadingCategories } = useCategoriesQuery()

  // Local state for the form so we don't save on every keystroke
  const [localSettings, setLocalSettings] = useState<AppSettings>(settings)
  const [isSaved, setIsSaved] = useState(false)

  // Sync local state if global settings are reset
  useEffect(() => {
    setLocalSettings(settings)
  }, [settings])

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []
  const loadedModelsCount = categoriesData ? categoriesData.total : 0

  const handleSave = () => {
    updateSettings(localSettings)
    setIsSaved(true)
    setTimeout(() => setIsSaved(false), 3000)
  }

  const handleReset = () => {
    if (confirm('Are you sure you want to reset all settings to their default values?')) {
      resetDefaults()
    }
  }

  return (
    <div className="space-y-6 max-w-5xl pb-10">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Configure application preferences, inspection defaults, and view system status.
        </p>
      </div>

      <div className="flex gap-4 mb-6">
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
        
        {/* SECTION 1: Application */}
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
              <label className="text-sm font-medium">Theme</label>
              <select 
                className="w-full h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:border-accent-industrial"
                value={localSettings.theme}
                onChange={(e) => setLocalSettings({ ...localSettings, theme: e.target.value as any })}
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
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-offset-1 focus-visible:ring-offset-surface-card"
                checked={localSettings.compactMode}
                onChange={(e) => setLocalSettings({ ...localSettings, compactMode: e.target.checked })}
              />
            </div>

            <div className="flex items-center justify-between border-t border-line-border pt-4">
              <div>
                <label className="text-sm font-medium">Auto Refresh</label>
                <p className="text-xs text-ink-secondary">Automatically refresh dashboard data.</p>
              </div>
              <input 
                type="checkbox" 
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-offset-1 focus-visible:ring-offset-surface-card"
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
                  onChange={(e) => setLocalSettings({ ...localSettings, refreshInterval: parseInt(e.target.value) || 30 })}
                />
              </div>
            )}
          </CardContent>
        </Card>

        {/* SECTION 2: Inspection */}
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
              <label className="text-sm font-medium">Default Product Category</label>
              <select 
                className="w-full h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:border-accent-industrial capitalize"
                value={localSettings.defaultCategory}
                onChange={(e) => setLocalSettings({ ...localSettings, defaultCategory: e.target.value })}
              >
                <option value="">-- Select Category --</option>
                {categories.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </div>
            
            <div className="flex items-center justify-between border-t border-line-border pt-4">
              <div>
                <label className="text-sm font-medium">Enable Heatmap Visualization</label>
                <p className="text-xs text-ink-secondary">Generate GradCAM heatmaps on failed inspections.</p>
              </div>
              <input 
                type="checkbox" 
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-offset-1 focus-visible:ring-offset-surface-card"
                checked={localSettings.enableHeatmap}
                onChange={(e) => setLocalSettings({ ...localSettings, enableHeatmap: e.target.checked })}
              />
            </div>

            <div className="flex items-center justify-between">
              <div>
                <label className="text-sm font-medium">Save Reports Automatically</label>
                <p className="text-xs text-ink-secondary">Persist Markdown reports after inference.</p>
              </div>
              <input 
                type="checkbox" 
                className="h-4 w-4 rounded border-line-border text-accent-industrial focus:ring-accent-industrial bg-surface-base focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-offset-1 focus-visible:ring-offset-surface-card"
                checked={localSettings.saveReportsAutomatically}
                onChange={(e) => setLocalSettings({ ...localSettings, saveReportsAutomatically: e.target.checked })}
              />
            </div>

            <div className="space-y-3 border-t border-line-border pt-4">
              <div className="flex justify-between items-center">
                <label className="text-sm font-medium">Confidence Threshold Warning</label>
                <span className="text-xs font-bold bg-surface-subtle px-2 py-1 rounded">
                  {(localSettings.confidenceThreshold * 100).toFixed(0)}%
                </span>
              </div>
              <input 
                type="range" 
                min="0.5" 
                max="1.0" 
                step="0.05"
                className="w-full accent-accent-industrial focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:ring-offset-1 focus-visible:ring-offset-surface-card rounded"
                value={localSettings.confidenceThreshold}
                onChange={(e) => setLocalSettings({ ...localSettings, confidenceThreshold: parseFloat(e.target.value) })}
              />
              <p className="text-xs text-ink-secondary">Flag predictions with confidence below this threshold.</p>
            </div>
          </CardContent>
        </Card>

        {/* SECTION 3: User */}
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <UserIcon className="h-5 w-5 text-ink-secondary" />
              <CardTitle>User Profile</CardTitle>
            </div>
            <CardDescription>Current authenticated session information.</CardDescription>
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
                <span className="text-sm text-ink-secondary">Session Status</span>
                <Badge variant="pass" className="w-fit">Active</Badge>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* SECTION 4: System */}
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Server className="h-5 w-5 text-ink-secondary" />
              <CardTitle>System Information</CardTitle>
            </div>
            <CardDescription>Backend environment and status.</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">API Status</span>
                {isLoadingHealth ? (
                  <Skeleton className="h-5 w-20" />
                ) : healthData ? (
                  <div className="flex items-center gap-2 text-sm font-medium text-status-pass">
                    <Activity className="h-4 w-4" /> Healthy
                  </div>
                ) : (
                  <div className="flex items-center gap-2 text-sm font-medium text-status-fail">
                    <AlertTriangle className="h-4 w-4" /> Offline
                  </div>
                )}
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">Backend Version</span>
                <span className="text-sm font-medium">
                  {isLoadingHealth ? <Skeleton className="h-5 w-16" /> : healthData?.version || 'Unknown'}
                </span>
              </div>
              <div className="grid grid-cols-2 border-b border-line-border pb-3">
                <span className="text-sm text-ink-secondary">Loaded Models</span>
                <span className="text-sm font-medium">
                  {isLoadingCategories ? <Skeleton className="h-5 w-10" /> : `${loadedModelsCount} Trained`}
                </span>
              </div>
              <div className="grid grid-cols-2">
                <span className="text-sm text-ink-secondary">Build Version</span>
                <span className="text-sm font-medium">v1.0.0-beta.4</span>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
