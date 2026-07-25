import { Navigate, Route, Routes } from 'react-router-dom'
import { AuthGate, GuestGate } from '@/app/AuthGate'
import { RoleRoute } from '@/app/RoleRoute'
import { AppShell } from '@/components/layout/AppShell'
import { DashboardPage } from '@/pages/dashboard/DashboardPage'
import { LoginPage } from '@/pages/login/LoginPage'
import { ShellPlaceholderPage } from '@/pages/_shared/ShellPlaceholderPage'

export function AppRoutes() {
  return (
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
            element={
              <ShellPlaceholderPage
                title="Inspect"
                phase="Phase 3"
                description="Upload, live camera capture, and the full inspection loop will be implemented here."
              />
            }
          />
          <Route
            path="/history"
            element={
              <ShellPlaceholderPage
                title="History"
                phase="Phase 4"
                description="Searchable audit log with filters and inspection detail drawer."
              />
            }
          />
          <Route
            path="/reports"
            element={
              <RoleRoute routeId="reports">
                <ShellPlaceholderPage
                  title="Reports"
                  phase="Phase 4"
                  description="Generated Markdown, JSON, and CSV report archive."
                />
              </RoleRoute>
            }
          />
          <Route
            path="/analytics"
            element={
              <RoleRoute routeId="analytics">
                <ShellPlaceholderPage
                  title="Analytics"
                  phase="Phase 5"
                  description="Trend charts and defect breakdowns for engineers and managers."
                />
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
            element={
              <ShellPlaceholderPage
                title="Settings"
                phase="Phase 5–6"
                description="Thresholds, notifications, and plant configuration."
              />
            }
          />
        </Route>
      </Route>

      <Route path="*" element={<Navigate to="/dashboard" replace />} />
    </Routes>
  )
}
