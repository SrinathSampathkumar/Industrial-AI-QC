import { useMutation } from '@tanstack/react-query'
import { authenticateDevUser } from '@/lib/auth/dev-auth'
import type { LoginFormValues, SessionUser } from '@/lib/schemas/api'
import { useSessionStore } from '@/store/session-store'

const AUTH_MODE = import.meta.env.VITE_AUTH_MODE ?? 'dev'

function createDevToken(user: SessionUser): string {
  return `dev.${btoa(JSON.stringify({ sub: user.id, role: user.role }))}`
}

async function loginRequest(values: LoginFormValues): Promise<SessionUser> {
  if (AUTH_MODE === 'dev') {
    const user = authenticateDevUser(values.email, values.password)
    if (!user) {
      throw new Error('Incorrect email or password')
    }
    return user
  }

  throw new Error(
    'API authentication is not configured yet. Set VITE_AUTH_MODE=dev for local development.',
  )
}

export function useLoginMutation() {
  const setSession = useSessionStore((s) => s.setSession)

  return useMutation({
    mutationFn: async (values: LoginFormValues) => {
      const user = await loginRequest(values)
      const token = createDevToken(user)
      setSession(token, user, values.rememberDevice ?? false)
      return user
    },
  })
}

export function useLogout() {
  const clearSession = useSessionStore((s) => s.clearSession)
  return () => clearSession()
}

export function useCurrentUser() {
  return useSessionStore((s) => s.user)
}

export function useIsAuthenticated() {
  return useSessionStore((s) => s.isAuthenticated())
}
