import { Suspense, lazy } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { AuthGate, GuestGate } from '@/app/AuthGate'
import { RoleRoute } from '@/app/RoleRoute'
import { AppShell } from '@/components/layout/AppShell'
import { ShellPlaceholderPage } from '@/pages/_shared/ShellPlaceholderPage'
import { PageLoader } from '@/components/ui/page-loader'

// Lazy-loaded pages
const DashboardPage = lazy(() => import('@/pages/dashboard/DashboardPage').then(m => ({ default: m.DashboardPage })))
const InspectPage = lazy(() => import('@/pages/inspect/InspectPage').then(m => ({ default: m.InspectPage })))
const HistoryPage = lazy(() => import('@/pages/history/HistoryPage').then(m => ({ default: m.HistoryPage })))
const ReportsPage = lazy(() => import('@/pages/reports/ReportsPage').then(m => ({ default: m.ReportsPage })))
const AnalyticsPage = lazy(() => import('@/pages/analytics/AnalyticsPage').then(m => ({ default: m.AnalyticsPage })))
const SettingsPage = lazy(() => import('@/pages/settings/SettingsPage').then(m => ({ default: m.SettingsPage })))
const LoginPage = lazy(() => import('@/pages/login/LoginPage').then(m => ({ default: m.LoginPage })))

export function AppRoutes() {
  return (
    <Suspense fallback={<PageLoader />}>
      <Routes>
        <Route element={<GuestGate />}>
          <Route path="/login" element={<LoginPage />} />
        </Route>

        <Route element={<AuthGate />}>
          <Route element={<AppShell />}>
            <Route index element={<Navigate to="/dashboard" replace />} />
            <Route path="/dashboard" element={<DashboardPage />} />

            <Route
              path="/inspect"
              element={<InspectPage />}
            />
            <Route
              path="/history"
              element={<HistoryPage />}
            />
            <Route
              path="/reports"
              element={
                <RoleRoute routeId="reports">
                  <ReportsPage />
                </RoleRoute>
              }
            />
            <Route
              path="/analytics"
              element={
                <RoleRoute routeId="analytics">
                  <AnalyticsPage />
                </RoleRoute>
              }
            />
            <Route
              path="/alerts"
              element={
                <RoleRoute routeId="alerts">
                  <ShellPlaceholderPage
                    title="Alerts"
                    phase="Phase 5"
                    description="Active alerts and flagged-for-review queue."
                  />
                </RoleRoute>
              }
            />
            <Route
              path="/product-lines"
              element={
                <RoleRoute routeId="product-lines">
                  <ShellPlaceholderPage
                    title="Product Lines"
                    phase="Phase 5"
                    description="Category configuration and training status."
                  />
                </RoleRoute>
              }
            />
            <Route
              path="/cameras"
              element={
                <RoleRoute routeId="cameras">
                  <ShellPlaceholderPage
                    title="Cameras / Stations"
                    phase="Phase 5"
                    description="Station registry and connection health."
                  />
                </RoleRoute>
              }
            />
            <Route
              path="/users"
              element={
                <RoleRoute routeId="users">
                  <ShellPlaceholderPage
                    title="Users"
                    phase="Phase 5"
                    description="Team invites and role management."
                  />
                </RoleRoute>
              }
            />
            <Route
              path="/settings"
              element={<SettingsPage />}
            />
          </Route>
        </Route>

        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Routes>
    </Suspense>
  )
}
