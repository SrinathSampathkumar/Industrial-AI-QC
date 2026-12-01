import { Link } from 'react-router-dom'
import { Package, Server, ShieldAlert, Cpu, Scan, Layers, Info, AlertTriangle } from 'lucide-react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { BarChart } from '@/components/ui/bar-chart'
import { DefectBadges } from '@/components/ui/defect-badges'
import { useCurrentUser } from '@/hooks/use-auth'
import { useHealthQuery, useCategoriesQuery, useModelsQuery } from '@/hooks/use-system'
import { useAnalyticsQuery } from '@/hooks/use-analytics'
import { deriveSystemStatus } from '@/lib/status-helpers'
import { formatRoleLabel, formatCategoryName } from '@/lib/utils'

export function DashboardPage() {
  const user = useCurrentUser()
  const role = user?.role || 'operator'

  const { data: health, isLoading: isLoadingHealth, isError: isHealthError } = useHealthQuery()
  const { data: categories, isLoading: isLoadingCategories } = useCategoriesQuery()
  const { data: models } = useModelsQuery()
  const { data: analytics, isLoading: isLoadingAnalytics } = useAnalyticsQuery(7, 'all')

  const sysStatus = deriveSystemStatus(health, {
    isLoading: isLoadingHealth,
    isError: isHealthError,
  })

  const isOffline = !sysStatus.backendReachable && !isLoadingHealth
  const availableCategoriesCount = categories?.total ?? 0
  const residentModels = health?.selected_model_loaded ?? []
  const yoloAvailableCount = models?.yolo_models.filter((m) => m.available_for_demo || m.clean_research_eligible).length ?? 0

  const dailyBars =
    analytics?.daily_trend.map((d) => ({
      label: d.date.slice(5),
      value: d.pass + d.fail + d.unthresholded,
    })) ?? []

  return (
    <div className="space-y-6 pb-8">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Operations Center</h1>
          <p className="mt-1 text-sm text-ink-secondary">
            Logged in as {formatRoleLabel(role)}
            {user?.assignedStation ? ` • ${user.assignedStation}` : ''}
          </p>
        </div>

        <Badge variant={sysStatus.apiBadgeVariant} className="w-fit gap-2 py-1.5 px-3">
          <span
            className={`h-2 w-2 rounded-full ${
              sysStatus.pipelineReady
                ? 'bg-status-pass'
                : sysStatus.backendReachable
                  ? 'bg-status-warning'
                  : 'bg-status-fail'
            }`}
          />
          {isLoadingHealth ? 'Checking Backend...' : sysStatus.apiBadgeLabel}
        </Badge>
      </div>

      {health?.benchmark_demo_mode && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-[var(--radius-md)] border border-line-border bg-surface-card p-3.5 text-sm"
        >
          <Info className="h-4 w-4 text-ink-secondary mt-0.5 shrink-0" />
          <div className="space-y-0.5">
            <p className="font-medium text-ink-primary">Benchmark Demonstration Mode Active</p>
            <p className="text-xs text-ink-secondary">
              {health.benchmark_disclosure}
            </p>
          </div>
        </div>
      )}

      {isOffline && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-[var(--radius-md)] border border-status-fail/30 bg-status-fail/10 p-3.5 text-sm text-status-fail"
        >
          <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
          <div>
            <p className="font-medium">Backend Offline</p>
            <p className="text-xs opacity-90">{sysStatus.statusExplanation}</p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-6 gap-6">
        {/* Yield / Inspection Summary Hero */}
        <Card className="col-span-full lg:col-span-4 bg-surface-card">
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">Real Inspection Summary (Last 7 Days)</CardTitle>
              <CardDescription>Computed solely from persisted application inspection records</CardDescription>
            </div>
            <Button asChild size="sm">
              <Link to="/inspect">
                <Scan className="h-4 w-4 mr-1.5" />
                Inspect Image
              </Link>
            </Button>
          </CardHeader>
          <CardContent>
            {isLoadingAnalytics ? (
              <div className="space-y-3">
                <Skeleton className="h-12 w-40" />
                <Skeleton className="h-24 w-full" />
              </div>
            ) : isOffline ? (
              <EmptyState
                className="min-h-[180px] border-none bg-transparent"
                icon={Server}
                title="Telemetry unavailable"
                description="Connect the FastAPI backend to load recorded inspection volume and yield metrics."
              />
            ) : !analytics || analytics.empty ? (
              <EmptyState
                className="min-h-[180px] border-none bg-transparent"
                icon={Scan}
                title="No inspections recorded yet"
                description="Run a real inspection under Manual Inspection to populate live volume, yield, and defect metrics."
              />
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div className="rounded-md border border-line-border bg-surface-base p-4">
                  <p className="text-xs text-ink-secondary uppercase tracking-wider">Total Runs</p>
                  <p className="text-2xl font-bold mt-1">{analytics.kpis.total_inspections}</p>
                </div>
                <div className="rounded-md border border-line-border bg-surface-base p-4">
                  <p className="text-xs text-ink-secondary uppercase tracking-wider">Pass Rate</p>
                  <p className="text-2xl font-bold mt-1 text-status-pass">
                    {analytics.kpis.pass_rate != null ? `${analytics.kpis.pass_rate}%` : 'N/A'}
                  </p>
                </div>
                <div className="rounded-md border border-line-border bg-surface-base p-4">
                  <p className="text-xs text-ink-secondary uppercase tracking-wider">Fail / Unthresh.</p>
                  <p className="text-2xl font-bold mt-1">
                    {analytics.kpis.fail_count} / {analytics.kpis.unthresholded_count}
                  </p>
                </div>
                <div className="rounded-md border border-line-border bg-surface-base p-4">
                  <p className="text-xs text-ink-secondary uppercase tracking-wider">Avg Proc. Time</p>
                  <p className="text-2xl font-bold mt-1">
                    {analytics.kpis.avg_processing_time_s != null ? `${analytics.kpis.avg_processing_time_s}s` : 'N/A'}
                  </p>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Truthful System Readiness Widget */}
        <Card className="col-span-full lg:col-span-2">
          <CardHeader>
            <CardTitle className="text-base">System & Model Readiness</CardTitle>
            <CardDescription>{sysStatus.statusExplanation}</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center justify-between border-b border-line-border pb-2.5">
              <div className="flex items-center gap-2.5">
                <Server className="h-4 w-4 text-ink-secondary" />
                <span className="font-medium">Backend API</span>
              </div>
              {isLoadingHealth ? (
                <Skeleton className="h-4 w-16" />
              ) : (
                <Badge variant={sysStatus.apiBadgeVariant}>
                  {sysStatus.backendReachable ? health?.status : 'Offline'}
                </Badge>
              )}
            </div>

            <div className="flex items-center justify-between border-b border-line-border pb-2.5">
              <div className="flex items-center gap-2.5">
                <Package className="h-4 w-4 text-ink-secondary" />
                <span className="font-medium">PatchCore Categories</span>
              </div>
              {isLoadingCategories ? (
                <Skeleton className="h-4 w-12" />
              ) : (
                <span className="font-semibold">
                  {sysStatus.patchcoreReady ? `${availableCategoriesCount} Ready` : 'Unavailable'}
                </span>
              )}
            </div>

            <div className="flex items-center justify-between border-b border-line-border pb-2.5">
              <div className="flex items-center gap-2.5">
                <Layers className="h-4 w-4 text-ink-secondary" />
                <span className="font-medium">YOLO11s Models</span>
              </div>
              <span className="font-semibold">
                {sysStatus.yoloReady ? `${yoloAvailableCount || 'Ready'}` : 'Unavailable'}
              </span>
            </div>

            <div className="flex items-center justify-between border-b border-line-border pb-2.5">
              <div className="flex items-center gap-2.5">
                <Cpu className="h-4 w-4 text-ink-secondary" />
                <span className="font-medium">GPU Inference</span>
              </div>
              <span
                className={`font-semibold text-xs text-right ${
                  sysStatus.gpuOperational
                    ? 'text-status-pass'
                    : sysStatus.backendReachable
                      ? 'text-ink-secondary'
                      : 'text-status-fail'
                }`}
              >
                {sysStatus.gpuLabel}
              </span>
            </div>

            <div className="flex items-center justify-between pt-0.5 text-xs text-ink-secondary">
              <span>Resident in Memory (Lazy)</span>
              <span className="font-mono text-ink-primary truncate max-w-[170px]" title={residentModels.join(', ') || 'None'}>
                {residentModels.length > 0 ? residentModels.join(', ') : 'None (unloaded)'}
              </span>
            </div>
          </CardContent>
        </Card>

        {/* Daily Volume */}
        <Card className="col-span-full md:col-span-1 lg:col-span-3 flex flex-col">
          <CardHeader>
            <CardTitle className="text-base">Daily Inspection Volume</CardTitle>
            <CardDescription>
              {analytics && !analytics.empty
                ? `${analytics.kpis.total_inspections} total recorded inspections`
                : 'No volume history yet'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 flex flex-col justify-end min-h-[200px]">
            {dailyBars.length > 0 ? (
              <div className="h-48">
                <BarChart data={dailyBars} />
              </div>
            ) : (
              <EmptyState
                className="min-h-[160px] border-none bg-transparent"
                icon={Package}
                title="No daily volume data"
                description="Recorded daily inspection counts will appear here after your first inspection."
              />
            )}
          </CardContent>
        </Card>

        {/* Recent Findings */}
        <Card className="col-span-full lg:col-span-3">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <div className="space-y-1">
              <CardTitle className="text-base">Recent Non-Pass / Unthresholded Findings</CardTitle>
              <CardDescription>Latest recorded FAIL or UNTHRESHOLDED runs</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {!analytics || analytics.empty || analytics.recent_defects.length === 0 ? (
              <EmptyState
                className="min-h-[160px] border-none bg-transparent"
                icon={ShieldAlert}
                title="No recorded findings"
                description="Recent anomalous or unthresholded inspection records will appear here."
              />
            ) : (
              <div className="space-y-3 mt-2">
                {analytics.recent_defects.map((defect) => (
                  <div
                    key={defect.id}
                    className="flex items-center justify-between gap-3 p-3 rounded-md bg-surface-base border border-line-border"
                  >
                    <div className="min-w-0">
                      <DefectBadges defects={defect.defect_type} />
                      <p className="text-xs text-ink-secondary mt-1 truncate">
                        {formatCategoryName(defect.category)} • {new Date(defect.timestamp).toLocaleString()}
                      </p>
                    </div>
                    <Badge variant={defect.status === 'FAIL' ? 'fail' : 'warning'}>{defect.status}</Badge>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
