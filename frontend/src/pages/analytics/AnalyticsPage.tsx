import React, { useState } from 'react'
import { Activity, CheckCircle, XCircle, TrendingUp, Clock, LayoutDashboard } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { useAnalyticsQuery } from '@/hooks/use-analytics'
import { useCategoriesQuery } from '@/hooks/use-system'
import { formatDefectName, formatCategoryName } from '@/lib/utils'

function MetricCard({
  title,
  value,
  icon: Icon,
}: {
  title: string
  value: React.ReactNode
  icon: React.ComponentType<{ className?: string }>
}) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium text-ink-secondary">{title}</CardTitle>
        <Icon className="h-4 w-4 text-ink-secondary" />
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold">{value}</div>
      </CardContent>
    </Card>
  )
}

export function AnalyticsPage() {
  const [filterDays, setFilterDays] = useState(30)
  const [filterCategory, setFilterCategory] = useState('all')

  const { data, isLoading, isError, error } = useAnalyticsQuery(filterDays, filterCategory)
  const { data: categoriesData } = useCategoriesQuery()
  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  if (isLoading) {
    return (
      <div className="space-y-6 p-1">
        <Skeleton className="h-10 w-48" />
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
          {[...Array(6)].map((_, i) => <Skeleton key={i} className="h-24" />)}
        </div>
      </div>
    )
  }

  if (isError || !data) {
    return <ErrorState title="Failed to load analytics" error={error as Error} />
  }

  return (
    <div className="space-y-6 pb-8">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Analytics</h1>
          <p className="mt-1 text-sm text-ink-secondary">
            Aggregated metrics derived exclusively from stored inspection records.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
          <select
            aria-label="Analytics time range"
            className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary"
            value={filterDays}
            onChange={(e) => setFilterDays(Number(e.target.value))}
          >
            <option value={7}>Last 7 Days</option>
            <option value={30}>Last 30 Days</option>
            <option value={90}>Last 90 Days</option>
          </select>
          <select
            aria-label="Analytics category filter"
            className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary"
            value={filterCategory}
            onChange={(e) => setFilterCategory(e.target.value)}
          >
            <option value="all">All Categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>{formatCategoryName(c)}</option>
            ))}
          </select>
        </div>
      </div>

      {data.empty ? (
        <EmptyState
          className="min-h-[340px]"
          icon={Activity}
          title="No analytics available yet"
          description="No real inspections exist for the selected period/category. Run an inspection to compute live statistics."
        />
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
            <MetricCard title="Total Inspections" value={data.kpis.total_inspections} icon={Activity} />
            <MetricCard
              title="PASS Rate"
              value={data.kpis.pass_rate != null ? `${data.kpis.pass_rate}%` : 'N/A'}
              icon={CheckCircle}
            />
            <MetricCard
              title="FAIL Rate"
              value={data.kpis.fail_rate != null ? `${data.kpis.fail_rate}%` : 'N/A'}
              icon={XCircle}
            />
            <MetricCard
              title="Avg Confidence"
              value={data.kpis.avg_confidence != null ? `${(data.kpis.avg_confidence * 100).toFixed(1)}%` : 'N/A'}
              icon={TrendingUp}
            />
            <MetricCard
              title="Avg Proc. Time"
              value={data.kpis.avg_processing_time_s != null ? `${data.kpis.avg_processing_time_s}s` : 'N/A'}
              icon={Clock}
            />
            <MetricCard title="Categories Tested" value={data.kpis.active_categories} icon={LayoutDashboard} />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card className="min-w-0">
              <CardHeader>
                <CardTitle>Daily Counts</CardTitle>
                <CardDescription>PASS / FAIL / UNTHRESHOLDED totals</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-sm">
                {data.daily_trend.map((day) => (
                  <div key={day.date} className="flex items-center justify-between border-b border-line-border pb-2">
                    <span className="font-mono text-xs">{day.date}</span>
                    <span className="text-xs">
                      PASS {day.pass} • FAIL {day.fail} • UNTHRESHOLDED {day.unthresholded}
                    </span>
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card className="min-w-0">
              <CardHeader>
                <CardTitle>Category Breakdown</CardTitle>
                <CardDescription>Real inspection share by category</CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                {data.category_distribution.map((c) => (
                  <div key={c.category} className="space-y-1 text-xs">
                    <div className="flex justify-between">
                      <span>{formatCategoryName(c.category)}</span>
                      <span className="font-medium">
                        {c.count} ({c.percentage}%)
                      </span>
                    </div>
                    <div className="w-full bg-surface-subtle rounded-full h-2">
                      <div className="h-2 rounded-full bg-brand-primary" style={{ width: `${c.percentage}%` }} />
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          <Card className="min-w-0">
            <CardHeader>
              <CardTitle>Defect Distribution</CardTitle>
              <CardDescription>Observed defects recorded across inspections</CardDescription>
            </CardHeader>
            <CardContent>
              {data.defect_distribution.length === 0 ? (
                <p className="text-sm text-ink-secondary">No specific named defect labels recorded in this period.</p>
              ) : (
                <div className="space-y-2 text-xs">
                  {data.defect_distribution.map((d) => (
                    <div key={d.defect} className="flex justify-between border-b border-line-border pb-1.5">
                      <span>{formatDefectName(d.defect)}</span>
                      <span className="font-medium">
                        {d.count} ({d.percentage}%)
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}
