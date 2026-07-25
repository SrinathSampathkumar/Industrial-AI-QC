import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export interface AppSettings {
  // Application
  theme: 'dark' | 'light' | 'system'
  compactMode: boolean
  autoRefresh: boolean
  refreshInterval: number

  // Inspection
  defaultCategory: string
  enableHeatmap: boolean
  saveReportsAutomatically: boolean
  confidenceThreshold: number
}

interface SettingsState {
  settings: AppSettings
  updateSettings: (newSettings: Partial<AppSettings>) => void
  resetDefaults: () => void
}

const defaultSettings: AppSettings = {
  theme: 'dark',
  compactMode: false,
  autoRefresh: true,
  refreshInterval: 30,
  defaultCategory: 'bottle',
  enableHeatmap: true,
  saveReportsAutomatically: false,
  confidenceThreshold: 0.85,
}

// TODO: Replace localStorage persistence with backend API calls once GET/POST /settings endpoints are implemented
export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      settings: defaultSettings,
      updateSettings: (newSettings) => 
        set((state) => ({ 
          settings: { ...state.settings, ...newSettings } 
        })),
      resetDefaults: () => set({ settings: defaultSettings }),
    }),
    {
      name: 'qc-app-settings',
    }
  )
)
