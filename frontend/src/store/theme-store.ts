import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type ThemeMode = 'light' | 'dark' | 'system'

type ThemeState = {
  mode: ThemeMode
  setMode: (mode: ThemeMode) => void
  resolvedTheme: () => 'light' | 'dark'
}

function resolveSystemTheme(): 'light' | 'dark' {
  if (typeof window === 'undefined') return 'light'
  return window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light'
}

export function applyThemeClass(mode: ThemeMode) {
  const root = document.documentElement
  const resolved = mode === 'system' ? resolveSystemTheme() : mode
  root.classList.toggle('dark', resolved === 'dark')
}

export const useThemeStore = create<ThemeState>()(
  persist(
    (set, get) => ({
      mode: 'system',
      setMode: (mode) => {
        applyThemeClass(mode)
        set({ mode })
      },
      resolvedTheme: () => {
        const mode = get().mode
        return mode === 'system' ? resolveSystemTheme() : mode
      },
    }),
    {
      name: 'industrial-ai-qc-theme',
      onRehydrateStorage: () => (state) => {
        if (state) applyThemeClass(state.mode)
      },
    },
  ),
)
