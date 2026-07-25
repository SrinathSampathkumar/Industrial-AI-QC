import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { SessionUser } from '@/lib/schemas/api'

type SessionState = {
  token: string | null
  user: SessionUser | null
  setSession: (token: string, user: SessionUser, remember: boolean) => void
  clearSession: () => void
  isAuthenticated: () => boolean
}

const STORAGE_KEY = 'industrial-ai-qc-session'

export const useSessionStore = create<SessionState>()(
  persist(
    (set, get) => ({
      token: null,
      user: null,
      setSession: (token, user) => {
        set({ token, user })
      },
      clearSession: () => set({ token: null, user: null }),
      isAuthenticated: () => Boolean(get().token && get().user),
    }),
    {
      name: STORAGE_KEY,
      partialize: (state) => ({
        token: state.token,
        user: state.user,
      }),
    },
  ),
)
