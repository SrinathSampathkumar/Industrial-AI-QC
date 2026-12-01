import { useState, useEffect, useMemo } from 'react'
import { Search, Filter, CheckCircle, XCircle, AlertTriangle, FileText, Download, Image as ImageIcon } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'

import { fetchReportMarkdown, useReportsQuery, type ReportRecord } from '@/hooks/use-reports'
import { useCategoriesQuery } from '@/hooks/use-system'
import { useSettingsStore } from '@/store/settings'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { DefectBadges } from '@/components/ui/defect-badges'
import { formatCategoryName } from '@/lib/utils'

export function ReportsPage() {
  const [search, setSearch] = useState('')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterCategory, setFilterCategory] = useState<string>('all')
  const [filterDate, setFilterDate] = useState<string>('all')
  const [page, setPage] = useState(1)

  const {
    data: reportsData,
    isLoading: isLoadingReports,
    isError: isReportsError,
    error: reportsError,
  } = useReportsQuery({
    search,
    category: filterCategory,
    status: filterStatus,
    days: filterDate === 'today' ? 1 : filterDate === 'week' ? 7 : undefined,
    page,
    pageSize: 25,
  })
  const { data: categoriesData } = useCategoriesQuery()
  const { settings } = useSettingsStore()
  const cellPadding = settings.compactMode ? 'px-3 py-1.5' : 'px-4 py-2.5'

  const [selectedReport, setSelectedReport] = useState<ReportRecord | null>(null)
  const items = useMemo(() => reportsData?.items ?? [], [reportsData])
  const total = reportsData?.total ?? 0
  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  useEffect(() => {
    setPage(1)
  }, [search, filterStatus, filterCategory, filterDate])

  useEffect(() => {
    if (items.length > 0 && (!selectedReport || !items.some((r) => r.id === selectedReport.id))) {
      setSelectedReport(items[0])
    } else if (items.length === 0) {
      setSelectedReport(null)
    }
  }, [items, selectedReport])

  const triggerDownload = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  const handleDownloadJSON = () => {
    if (!selectedReport) return
    triggerDownload(JSON.stringify(selectedReport, null, 2), `report-${selectedReport.id}.json`, 'application/json')
  }

  const handleDownloadCSV = () => {
    if (!selectedReport) return
    const headers = [
      'id',
      'timestamp',
      'filename',
      'category',
      'status',
      'calibration_status',
      'defect_type',
      'confidence',
      'raw_anomaly_score',
      'threshold',
      'yolo_model_id',
      'yolo_seed',
      'processing_time_s',
    ]
    const row = [
      selectedReport.id,
      selectedReport.timestamp,
      selectedReport.filename,
      selectedReport.category,
      selectedReport.status,
      selectedReport.calibration_status ?? '',
      selectedReport.defect_type ?? '',
      selectedReport.confidence ?? '',
      selectedReport.raw_anomaly_score ?? '',
      selectedReport.threshold ?? '',
      selectedReport.yolo_model_id ?? '',
      selectedReport.yolo_seed ?? '',
      selectedReport.processing_time_s,
    ]
    triggerDownload(headers.join(',') + '\n' + row.join(',') + '\n', `report-${selectedReport.id}.csv`, 'text/csv')
  }

  const handleDownloadMarkdown = async () => {
    if (!selectedReport) return
    const md = await fetchReportMarkdown(selectedReport.id)
    triggerDownload(md, `report-${selectedReport.id}.md`, 'text/markdown')
  }

  return (
    <div className="space-y-6 flex flex-col">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Reports</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Inspect persisted inspection reports, heatmaps, calibration provenance, and exports.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3 min-h-[560px]">
        <Card className="lg:col-span-2 flex flex-col min-w-0">
          <CardHeader className="pb-4 space-y-3">
            <CardTitle>Inspection Reports ({total})</CardTitle>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 w-full">
              <div className="relative min-w-0 sm:col-span-2 lg:col-span-1">
                <Search className="absolute left-3 top-2.5 h-4 w-4 text-ink-secondary pointer-events-none" />
                <Input
                  type="search"
                  placeholder="Search ID or defect..."
                  className="pl-9 bg-surface-base h-9 text-sm w-full"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>
              <select
                aria-label="Filter by date"
                className="h-9 w-full rounded-md border border-line-border bg-surface-base px-2.5 py-1 text-sm text-ink-primary"
                value={filterDate}
                onChange={(e) => setFilterDate(e.target.value)}
              >
                <option value="all">All Dates</option>
                <option value="today">Last 24 Hours</option>
                <option value="week">Last 7 Days</option>
              </select>
              <select
                aria-label="Filter by status"
                className="h-9 w-full rounded-md border border-line-border bg-surface-base px-2.5 py-1 text-sm text-ink-primary"
                value={filterStatus}
                onChange={(e) => setFilterStatus(e.target.value)}
              >
                <option value="all">All Status</option>
                <option value="PASS">PASS</option>
                <option value="FAIL">FAIL</option>
                <option value="UNTHRESHOLDED">UNTHRESHOLDED</option>
              </select>
              <select
                aria-label="Filter by category"
                className="h-9 w-full rounded-md border border-line-border bg-surface-base px-2.5 py-1 text-sm text-ink-primary"
                value={filterCategory}
                onChange={(e) => setFilterCategory(e.target.value)}
              >
                <option value="all">All Categories</option>
                {categories.map((cat) => (
                  <option key={cat} value={cat}>{formatCategoryName(cat)}</option>
                ))}
              </select>
            </div>
          </CardHeader>

          <CardContent className="flex-1 p-0 overflow-hidden border-t border-line-border">
            {isLoadingReports ? (
              <div className="p-6 space-y-4">
                {[...Array(5)].map((_, i) => (
                  <Skeleton key={i} className="h-12 w-full" />
                ))}
              </div>
            ) : isReportsError ? (
              <ErrorState
                className="h-full min-h-[300px] border-none bg-transparent"
                title="Failed to load reports"
                error={reportsError as Error}
              />
            ) : items.length === 0 ? (
              <EmptyState
                className="h-full min-h-[300px] border-none bg-transparent"
                icon={Filter}
                title="No reports recorded"
                description="Execute an inspection under Manual Inspection to generate real reports."
              />
            ) : (
              <div className="overflow-x-auto w-full">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead className="text-[11px] font-semibold tracking-wider text-ink-secondary uppercase bg-surface-subtle border-b border-line-border">
                    <tr>
                      <th className="px-4 py-3">Report ID</th>
                      <th className="px-4 py-3">Category</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3">Defects</th>
                      <th className="px-4 py-3 text-right">Score</th>
                      <th className="px-4 py-3 text-right">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line-border">
                    {items.map((report) => (
                      <tr
                        key={report.id}
                        onClick={() => setSelectedReport(report)}
                        className={`cursor-pointer transition-colors hover:bg-surface-base ${
                          selectedReport?.id === report.id ? 'bg-surface-base' : ''
                        }`}
                      >
                        <td className={`${cellPadding} whitespace-nowrap font-mono text-xs`}>{report.id}</td>
                        <td className={`${cellPadding} whitespace-nowrap font-medium`}>{formatCategoryName(report.category)}</td>
                        <td className={cellPadding}>
                          <Badge
                            variant={
                              report.status === 'PASS'
                                ? 'pass'
                                : report.status === 'UNTHRESHOLDED'
                                  ? 'warning'
                                  : 'fail'
                            }
                          >
                            {report.status}
                          </Badge>
                        </td>
                        <td className={cellPadding}>
                          <DefectBadges defects={report.defect_type} />
                        </td>
                        <td className={`${cellPadding} text-right tabular-nums`}>
                          {report.raw_anomaly_score != null ? report.raw_anomaly_score.toFixed(3) : '-'}
                        </td>
                        <td className={`${cellPadding} text-right tabular-nums text-ink-secondary`}>
                          {report.processing_time_s.toFixed(2)}s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="flex flex-col min-w-0">
          <CardHeader className="border-b border-line-border bg-surface-subtle">
            <CardTitle>Report Details</CardTitle>
            <CardDescription className="truncate">
              {selectedReport ? selectedReport.id : 'Select a report'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 overflow-y-auto p-5">
            {!selectedReport ? (
              <EmptyState
                className="h-full border-none bg-transparent"
                icon={ImageIcon}
                title="No report selected"
                description="Select a report from the table to inspect details and export."
              />
            ) : (
              <div className="space-y-5 text-xs">
                <div
                  className={`p-3.5 rounded-lg flex items-center gap-3 ${
                    selectedReport.status === 'PASS'
                      ? 'bg-status-pass/10 text-status-pass border border-status-pass/20'
                      : selectedReport.status === 'UNTHRESHOLDED'
                        ? 'bg-status-warning/10 text-status-warning border border-status-warning/20'
                        : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                  }`}
                >
                  {selectedReport.status === 'PASS' ? (
                    <CheckCircle className="h-5 w-5 shrink-0" />
                  ) : selectedReport.status === 'UNTHRESHOLDED' ? (
                    <AlertTriangle className="h-5 w-5 shrink-0" />
                  ) : (
                    <XCircle className="h-5 w-5 shrink-0" />
                  )}
                  <div>
                    <p className="font-bold text-base leading-none">{selectedReport.status}</p>
                    <p className="mt-1 opacity-90">{selectedReport.filename}</p>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <p className="text-ink-secondary uppercase">Raw Score</p>
                    <p className="font-medium mt-0.5">
                      {selectedReport.raw_anomaly_score != null ? selectedReport.raw_anomaly_score.toFixed(4) : 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-ink-secondary uppercase">Threshold</p>
                    <p className="font-medium mt-0.5">
                      {selectedReport.threshold != null ? selectedReport.threshold.toFixed(4) : 'None'}
                    </p>
                  </div>
                  <div className="col-span-2">
                    <p className="text-ink-secondary uppercase">Calibration Status</p>
                    <p className="font-mono mt-0.5 break-all">{selectedReport.calibration_status || 'N/A'}</p>
                  </div>
                </div>

                {selectedReport.heatmap_base64 && (
                  <div className="space-y-1.5">
                    <p className="font-medium text-ink-secondary uppercase">Anomaly Map Preview</p>
                    <img
                      src={`data:image/png;base64,${selectedReport.heatmap_base64}`}
                      alt="Persisted anomaly heatmap"
                      className="w-full rounded-md border border-line-border object-contain max-h-48 bg-black/5"
                    />
                  </div>
                )}

                <div className="space-y-2 border-t border-line-border pt-4">
                  <p className="font-medium uppercase text-ink-secondary">Export Real Report</p>
                  <Button className="w-full" size="sm" onClick={() => void handleDownloadMarkdown()}>
                    <FileText className="h-4 w-4 mr-1.5" />
                    Download Markdown Report
                  </Button>
                  <div className="grid grid-cols-2 gap-2">
                    <Button variant="secondary" size="sm" onClick={handleDownloadJSON}>
                      <Download className="h-3.5 w-3.5 mr-1" /> JSON
                    </Button>
                    <Button variant="secondary" size="sm" onClick={handleDownloadCSV}>
                      <Download className="h-3.5 w-3.5 mr-1" /> CSV
                    </Button>
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
