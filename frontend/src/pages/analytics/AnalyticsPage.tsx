import React, { useState } from 'react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Activity, CheckCircle, XCircle, TrendingUp, Clock, LayoutDashboard } from 'lucide-react'
import { Skeleton } from '@/components/ui/skeleton'
import { useAnalyticsQuery } from '@/hooks/use-analytics'
import { useCategoriesQuery } from '@/hooks/use-system'
import { ErrorState } from '@/components/ui/error-state'
import { formatDefectName, formatCategoryName } from '@/lib/utils'

function MetricCard({ title, value, icon: Icon, description }: { title: string; value: React.ReactNode; icon: any; description?: string }) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium text-ink-secondary">{title}</CardTitle>
        <Icon className="h-4 w-4 text-ink-secondary" />
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold">{value}</div>
        {description && <p className="text-xs text-ink-secondary mt-1">{description}</p>}
      </CardContent>
    </Card>
  )
}

function HorizontalBarChart({ data, title, colorClass }: { data: { label: string; value: number; percentage: number }[]; title: string; colorClass: string }) {
  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium">{title}</h3>
      <div className="space-y-3">
        {data.map((item, i) => (
          <div key={i} className="space-y-1">
            <div className="flex justify-between text-xs">
              <span>{formatDefectName(item.label)}</span>
              <span className="font-medium">{item.value} ({item.percentage.toFixed(1)}%)</span>
            </div>
            <div className="w-full bg-surface-subtle rounded-full h-2">
              <div className={`h-2 rounded-full ${colorClass}`} style={{ width: `${item.percentage}%` }} />
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function TrendChart({ data, title, dataKey, formatValue }: { data: any[]; title: string; dataKey: string; formatValue: (val: number) => string }) {
  const maxVal = Math.max(...data.map((d) => d[dataKey]), 1)
  
  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium">{title}</h3>
      <div className="h-40 flex items-end justify-between gap-2">
        {data.map((item, i) => {
          const heightPct = (item[dataKey] / maxVal) * 100
          return (
            <div key={i} className="flex flex-col items-center flex-1 group relative">
              <div className="absolute -top-8 bg-black text-white text-xs py-1 px-2 rounded opacity-0 group-hover:opacity-100 transition-opacity z-10 pointer-events-none whitespace-nowrap">
                {formatValue(item[dataKey])}
              </div>
              <div 
                className="w-full bg-brand-primary rounded-t-sm opacity-80 hover:opacity-100 transition-opacity" 
                style={{ height: `${Math.max(heightPct, 2)}%` }} 
              />
              <span className="text-[10px] text-ink-secondary mt-2 transform -rotate-45 origin-top-left translate-y-1">
                {item.date}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function AnalyticsPage() {
  const { data, isLoading, isError } = useAnalyticsQuery()
  const { data: categoriesData } = useCategoriesQuery()
  
  const [filterDate, setFilterDate] = useState('30d')
  const [filterCategory, setFilterCategory] = useState('all')

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  if (isLoading) {
    return (
      <div className="space-y-6 h-full p-1">
        <Skeleton className="h-10 w-48" />
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
          {[...Array(6)].map((_, i) => <Skeleton key={i} className="h-28" />)}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Skeleton className="h-64" />
          <Skeleton className="h-64" />
        </div>
      </div>
    )
  }

  if (isError || !data) {
    return (
      <div className="h-full">
        <ErrorState 
          title="Failed to load analytics" 
          description="Could not connect to analytics service."
        />
      </div>
    )
  }

  return (
    <div className="space-y-6 h-full">
      {/* Header & Filters */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Analytics</h1>
          <p className="mt-1 text-sm text-ink-secondary">
            Platform performance, defect trends, and quality metrics.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <select 
            className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-brand-primary"
            value={filterDate}
            onChange={(e) => setFilterDate(e.target.value)}
          >
            <option value="7d">Last 7 Days</option>
            <option value="30d">Last 30 Days</option>
            <option value="90d">Last 90 Days</option>
          </select>
          <select 
            className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm capitalize focus:outline-none focus:ring-2 focus:ring-brand-primary"
            value={filterCategory}
            onChange={(e) => setFilterCategory(e.target.value)}
          >
            <option value="all">All Categories</option>
            {categories.map(c => <option key={c} value={c}>{formatCategoryName(c)}</option>)}
          </select>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
        <MetricCard 
          title="Total Inspections" 
          value={data.kpis.totalInspections.toLocaleString()} 
          icon={Activity} 
        />
        <MetricCard 
          title="PASS Rate" 
          value={`${data.kpis.passRate}%`} 
          icon={CheckCircle} 
        />
        <MetricCard 
          title="FAIL Rate" 
          value={`${data.kpis.failRate}%`} 
          icon={XCircle} 
        />
        <MetricCard 
          title="Avg Confidence" 
          value={`${(data.kpis.avgConfidence * 100).toFixed(1)}%`} 
          icon={TrendingUp} 
        />
        <MetricCard 
          title="Avg Proc. Time" 
          value={`${data.kpis.avgProcessingTime}s`} 
          icon={Clock} 
        />
        <MetricCard 
          title="Active Categories" 
          value={data.kpis.activeCategories} 
          icon={LayoutDashboard} 
        />
      </div>

      {/* Charts Row 1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle>Inspection Volume Trend</CardTitle>
            <CardDescription>Daily PASS vs FAIL counts</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-48 flex items-end justify-between gap-1 mt-4">
              {data.charts.dailyTrend.map((item, i) => {
                const total = item.pass + item.fail
                const max = Math.max(...data.charts.dailyTrend.map(d => d.pass + d.fail))
                const heightPct = (total / max) * 100
                const failPct = (item.fail / total) * 100
                
                return (
                  <div key={i} className="flex flex-col items-center flex-1 group relative h-full justify-end">
                    <div className="absolute -top-10 bg-black text-white text-xs py-1 px-2 rounded opacity-0 group-hover:opacity-100 transition-opacity z-10 pointer-events-none whitespace-nowrap">
                      <div>Pass: {item.pass}</div>
                      <div>Fail: {item.fail}</div>
                    </div>
                    <div className="w-full flex flex-col justify-end" style={{ height: `${heightPct}%` }}>
                      <div className="w-full bg-status-pass rounded-t-sm opacity-90" style={{ height: `${100 - failPct}%` }} />
                      <div className="w-full bg-status-fail opacity-90" style={{ height: `${failPct}%` }} />
                    </div>
                    <span className="text-[10px] text-ink-secondary mt-2 block transform -rotate-45 origin-top-left translate-y-1">
                      {item.date}
                    </span>
                  </div>
                )
              })}
            </div>
            <div className="flex items-center justify-center gap-4 mt-8 pt-4 border-t border-line-border">
              <div className="flex items-center gap-2 text-xs text-ink-secondary"><div className="w-3 h-3 bg-status-pass rounded-sm" /> PASS</div>
              <div className="flex items-center gap-2 text-xs text-ink-secondary"><div className="w-3 h-3 bg-status-fail rounded-sm" /> FAIL</div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Distributions</CardTitle>
            <CardDescription>Defect types and product categories</CardDescription>
          </CardHeader>
          <CardContent className="grid grid-cols-2 gap-8">
            <HorizontalBarChart 
              title="Top Defect Types" 
              data={data.charts.defectDistribution.map(d => ({ label: d.defect, value: d.count, percentage: d.percentage }))} 
              colorClass="bg-status-fail" 
            />
            <HorizontalBarChart 
              title="Inspection by Category" 
              data={data.charts.categoryDistribution.map(d => ({ label: formatCategoryName(d.category), value: d.count, percentage: d.percentage }))} 
              colorClass="bg-brand-primary" 
            />
          </CardContent>
        </Card>
      </div>

      {/* Charts Row 2 & Tables */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle>Performance Trends</CardTitle>
          </CardHeader>
          <CardContent className="space-y-8">
            <TrendChart 
              title="Average Confidence Score" 
              data={data.charts.confidenceTrend} 
              dataKey="avg" 
              formatValue={(val) => `${(val * 100).toFixed(1)}%`} 
            />
            <div className="border-t border-line-border pt-4">
              <TrendChart 
                title="Average Processing Time (s)" 
                data={data.charts.processingTimeTrend} 
                dataKey="avg" 
                formatValue={(val) => `${val.toFixed(2)}s`} 
              />
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2 flex flex-col">
          <CardHeader>
            <CardTitle>Top Defective Categories</CardTitle>
            <CardDescription>Categories requiring immediate attention based on failure rates.</CardDescription>
          </CardHeader>
          <CardContent className="flex-1 overflow-auto p-0 border-t border-line-border">
            <table className="w-full text-sm text-left">
              <thead className="text-xs text-ink-secondary uppercase bg-surface-subtle">
                <tr>
                  <th className="px-6 py-3 font-medium">Category</th>
                  <th className="px-6 py-3 font-medium text-right">Fail Count</th>
                  <th className="px-6 py-3 font-medium text-right">Failure Rate</th>
                  <th className="px-6 py-3 font-medium text-right">Avg Confidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line-border">
                {data.tables.topDefectiveCategories.map((row, i) => (
                  <tr key={i} className="hover:bg-surface-subtle transition-colors">
                    <td className="px-6 py-4 font-medium capitalize">{formatCategoryName(row.category)}</td>
                    <td className="px-6 py-4 text-right text-status-fail font-medium">{row.failCount}</td>
                    <td className="px-6 py-4 text-right font-medium">
                      <span className={row.failurePercent > 3 ? 'text-status-fail' : ''}>
                        {row.failurePercent.toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-6 py-4 text-right tabular-nums">
                      {(row.avgConfidence * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>
      
    </div>
  )
}
