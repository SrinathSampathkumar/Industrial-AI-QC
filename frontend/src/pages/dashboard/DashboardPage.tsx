import { useHealthQuery, useCategoriesQuery } from '@/hooks/use-system'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { useCurrentUser } from '@/hooks/use-auth'
import { Badge } from '@/components/ui/badge'
import { Package, Server, ShieldAlert, AlertTriangle, TrendingUp, Cpu } from 'lucide-react'
import { Sparkline } from '@/components/ui/sparkline'
import { BarChart } from '@/components/ui/bar-chart'
import { formatRoleLabel, formatCategoryName } from '@/lib/utils'
import { DefectBadges } from '@/components/ui/defect-badges'

// Mock data for charts and stats
const MOCK_TODAY_STATS = {
  total: 1245,
  pass: 1201,
  fail: 44,
  yieldRate: 96.5,
}

const MOCK_SPARKLINE_DATA = [92, 94, 93, 96, 95, 96.5, 96.2, 96.8, 97.1, 96.5]
const MOCK_BAR_DATA = [
  { label: '6AM', value: 120 },
  { label: '8AM', value: 250 },
  { label: '10AM', value: 380 },
  { label: '12PM', value: 410 },
  { label: '2PM', value: 390 },
  { label: '4PM', value: 420 },
]

const MOCK_RECENT_DEFECTS = [
  { id: '1', category: 'bottle', type: 'broken_large', time: 'Just now', severity: 'high' },
  { id: '2', category: 'leather', type: 'cut', time: '2m ago', severity: 'medium' },
  { id: '3', category: 'cable', type: 'bent_wire', time: '15m ago', severity: 'high' },
  { id: '4', category: 'metal_nut', type: 'scratch', time: '42m ago', severity: 'low' },
  { id: '5', category: 'toothbrush', type: 'missing_bristle', time: '1h ago', severity: 'medium' },
]

export function DashboardPage() {
  const user = useCurrentUser()
  const role = user?.role || 'operator'

  const { data: health, isLoading: isLoadingHealth } = useHealthQuery()
  const { data: categories, isLoading: isLoadingCategories } = useCategoriesQuery()

  // Reusable Widgets
  const HeroKPIWidget = () => (
    <Card className="col-span-full md:col-span-2 lg:col-span-4 bg-ink-primary text-surface-card overflow-hidden relative">
      <CardContent className="p-6 md:p-10 flex flex-col md:flex-row items-center justify-between z-10 relative">
        <div className="space-y-2 text-center md:text-left mb-6 md:mb-0">
          <p className="text-sm font-medium text-surface-card/70 uppercase tracking-widest">Today's Yield Rate</p>
          <div className="text-5xl md:text-7xl font-bold tracking-tight">{MOCK_TODAY_STATS.yieldRate}%</div>
          <div className="flex items-center justify-center md:justify-start gap-2 text-sm text-status-pass mt-2">
            <TrendingUp className="h-4 w-4" />
            <span>+1.2% from yesterday</span>
          </div>
        </div>
        <div className="w-full md:w-1/2 h-24">
          <Sparkline data={MOCK_SPARKLINE_DATA} color="var(--status-pass)" strokeWidth={3} />
        </div>
      </CardContent>
    </Card>
  )

  const SystemStatusWidget = () => (
    <Card className="col-span-full md:col-span-1 lg:col-span-2">
      <CardHeader>
        <CardTitle className="text-base">System Status</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex items-center justify-between border-b border-line-border pb-3">
          <div className="flex items-center gap-3">
            <Server className="h-4 w-4 text-ink-secondary" />
            <span className="text-sm font-medium">Backend API</span>
          </div>
          {isLoadingHealth ? <Skeleton className="h-4 w-12" /> : (
            <Badge variant={health?.status === 'healthy' ? 'pass' : 'fail'}>
              {health?.status || 'Offline'}
            </Badge>
          )}
        </div>
        <div className="flex items-center justify-between border-b border-line-border pb-3">
          <div className="flex items-center gap-3">
            <Package className="h-4 w-4 text-ink-secondary" />
            <span className="text-sm font-medium">Active Models</span>
          </div>
          {isLoadingCategories ? <Skeleton className="h-4 w-8" /> : (
            <span className="text-sm font-semibold">{categories?.total || 0}</span>
          )}
        </div>
        <div className="flex items-center justify-between pb-1">
          <div className="flex items-center gap-3">
            <Cpu className="h-4 w-4 text-ink-secondary" />
            <span className="text-sm font-medium">GPU Inference</span>
          </div>
          <span className="text-sm font-semibold text-status-pass">Online</span>
        </div>
      </CardContent>
    </Card>
  )

  const RecentActivityWidget = () => (
    <Card className="col-span-full lg:col-span-3">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <div className="space-y-1">
          <CardTitle className="text-base">Recent Defects</CardTitle>
          <CardDescription>Live anomaly feed</CardDescription>
        </div>
        <div className="h-2 w-2 rounded-full bg-status-fail animate-pulse-slow" />
      </CardHeader>
      <CardContent>
        <div className="space-y-3 mt-2">
          {MOCK_RECENT_DEFECTS.map((defect, i) => (
            <div 
              key={defect.id} 
              className="flex items-center justify-between p-3 rounded-md bg-surface-base border border-line-border opacity-0 animate-[fade-in-up_0.4s_ease-out_forwards]"
              style={{ animationDelay: `${i * 0.1}s` }}
            >
              <div className="flex items-center gap-3">
                <div className={`p-1.5 rounded-sm ${defect.severity === 'high' ? 'bg-status-fail/10 text-status-fail' : 'bg-status-warning/10 text-status-warning'}`}>
                  {defect.severity === 'high' ? <ShieldAlert className="h-4 w-4" /> : <AlertTriangle className="h-4 w-4" />}
                </div>
                <div>
                  <div className="pt-1">
                    <DefectBadges defects={defect.type} />
                  </div>
                  <p className="text-xs text-ink-secondary mt-1">{formatCategoryName(defect.category)}</p>
                </div>
              </div>
              <div className="text-right">
                <p className="text-xs font-medium text-ink-secondary">{defect.time}</p>
                <Badge variant={defect.severity === 'high' ? 'fail' : 'warning'} className="mt-1 text-[10px] px-1.5 py-0">
                  {defect.severity}
                </Badge>
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )

  const VolumeChartWidget = () => (
    <Card className="col-span-full md:col-span-1 lg:col-span-2 flex flex-col">
      <CardHeader className="pb-2">
        <CardTitle className="text-base">Inspection Volume</CardTitle>
        <CardDescription>Processed today: {MOCK_TODAY_STATS.total.toLocaleString()}</CardDescription>
      </CardHeader>
      <CardContent className="flex-1 flex items-end">
        <BarChart data={MOCK_BAR_DATA} height={100} />
      </CardContent>
    </Card>
  )

  // Layout logic based on role
  return (
    <div className="space-y-6 max-w-[1400px]">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Operations Center</h1>
          <p className="mt-1 text-sm text-ink-secondary">
            {user ? `Logged in as ${formatRoleLabel(user.role)}` : 'Loading workspace…'}
          </p>
        </div>
        <div className="hidden md:flex items-center gap-2">
          <Badge variant="pass" className="gap-1.5 px-2.5 py-1 text-xs">
            <div className="h-1.5 w-1.5 rounded-full bg-white animate-pulse" />
            Live
          </Badge>
        </div>
      </div>

      <div className="grid gap-6 grid-cols-1 md:grid-cols-2 lg:grid-cols-7">
        {(role === 'manager' || role === 'supervisor' || role === 'admin' || role === 'operator') && (
          <HeroKPIWidget />
        )}
        
        {role === 'operator' && (
          <>
            <RecentActivityWidget />
            <div className="col-span-full lg:col-span-4 grid gap-6 md:grid-cols-2">
              <SystemStatusWidget />
              <VolumeChartWidget />
            </div>
          </>
        )}

        {(role === 'quality_engineer' || role === 'admin') && (
          <>
            <div className="col-span-full lg:col-span-4 grid gap-6 md:grid-cols-2">
              <SystemStatusWidget />
              <VolumeChartWidget />
              {/* Additional Quality Metrics could go here */}
            </div>
            <RecentActivityWidget />
          </>
        )}

        {(role === 'manager' || role === 'supervisor') && (
          <>
            <div className="col-span-full lg:col-span-4 grid gap-6 md:grid-cols-2">
              <VolumeChartWidget />
              <SystemStatusWidget />
            </div>
            <RecentActivityWidget />
          </>
        )}
      </div>
    </div>
  )
}
