import { Navigate, Outlet, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import { registerUnauthorizedHandler } from '@/lib/api-client'
import { useIsAuthenticated } from '@/hooks/use-auth'

export function AuthGate() {
  const isAuthenticated = useIsAuthenticated()
  const location = useLocation()

  useEffect(() => {
    registerUnauthorizedHandler(() => {
      window.location.assign('/login')
    })
  }, [])

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />
  }

  return <Outlet />
}

export function GuestGate() {
  const isAuthenticated = useIsAuthenticated()
  if (isAuthenticated) {
    return <Navigate to="/dashboard" replace />
  }
  return <Outlet />
}
