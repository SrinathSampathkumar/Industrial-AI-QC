import { useState, useEffect, useMemo } from 'react'
import { Search, Filter, XCircle, CheckCircle, AlertTriangle, Image as ImageIcon } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'

import { useHistoryQuery, type HistoryRecord } from '@/hooks/use-history'
import { useCategoriesQuery } from '@/hooks/use-system'
import { useSettingsStore } from '@/store/settings'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { DefectBadges } from '@/components/ui/defect-badges'
import { formatCategoryName } from '@/lib/utils'

export function HistoryPage() {
  const [search, setSearch] = useState('')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterCategory, setFilterCategory] = useState<string>('all')
  const [filterDays, setFilterDays] = useState<string>('all')
  const [page, setPage] = useState(1)

  const {
    data: historyData,
    isLoading: isLoadingHistory,
    isError: isHistoryError,
    error: historyError,
  } = useHistoryQuery({
    search,
    category: filterCategory,
    status: filterStatus,
    days: filterDays === 'all' ? undefined : Number(filterDays),
    page,
    pageSize: 25,
  })
  const { data: categoriesData } = useCategoriesQuery()

  const { settings } = useSettingsStore()
  const cellPadding = settings.compactMode ? 'px-3 py-2' : 'px-4 py-3'

  const [selectedRecord, setSelectedRecord] = useState<HistoryRecord | null>(null)
  const items = useMemo(() => historyData?.items ?? [], [historyData])
  const total = historyData?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / 25))
  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  useEffect(() => {
    setPage(1)
  }, [search, filterStatus, filterCategory, filterDays])

  useEffect(() => {
    if (items.length > 0 && (!selectedRecord || !items.some((i) => i.id === selectedRecord.id))) {
      setSelectedRecord(items[0])
    } else if (items.length === 0) {
      setSelectedRecord(null)
    }
  }, [items, selectedRecord])

  return (
    <div className="space-y-6 flex flex-col">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Inspection History</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Review persisted application inspections, filter by category or status, and inspect calibration details.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-3 min-h-[500px]">
        <Card className="md:col-span-2 flex flex-col min-w-0">
          <CardHeader className="pb-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Inspections ({total})</CardTitle>
              {totalPages > 1 && (
                <div className="flex items-center gap-2 text-xs">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    Prev
                  </Button>
                  <span className="text-ink-secondary">
                    {page} / {totalPages}
                  </span>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={page >= totalPages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next
                  </Button>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 w-full">
              <div className="relative min-w-0 sm:col-span-2 lg:col-span-1">
                <Search className="absolute left-3 top-2.5 h-4 w-4 text-ink-secondary pointer-events-none" />
                <Input
                  type="search"
                  placeholder="Search ID, file, defect..."
                  className="pl-9 bg-surface-base h-9 text-sm w-full"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>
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
              <select
                aria-label="Filter by date range"
                className="h-9 w-full rounded-md border border-line-border bg-surface-base px-2.5 py-1 text-sm text-ink-primary"
                value={filterDays}
                onChange={(e) => setFilterDays(e.target.value)}
              >
                <option value="all">All Dates</option>
                <option value="1">Last 24 Hours</option>
                <option value="7">Last 7 Days</option>
                <option value="30">Last 30 Days</option>
              </select>
            </div>
          </CardHeader>

          <CardContent className="flex-1 p-0 overflow-hidden border-t border-line-border">
            {isLoadingHistory ? (
              <div className="p-6 space-y-4">
                {[...Array(5)].map((_, i) => (
                  <Skeleton key={i} className="h-12 w-full" />
                ))}
              </div>
            ) : isHistoryError ? (
              <ErrorState
                className="h-full min-h-[300px] border-none bg-transparent"
                title="Failed to load history"
                error={historyError as Error}
              />
            ) : items.length === 0 ? (
              <EmptyState
                className="h-full min-h-[300px] border-none bg-transparent"
                icon={Filter}
                title="No inspection records"
                description={
                  search || filterStatus !== 'all' || filterCategory !== 'all' || filterDays !== 'all'
                    ? 'No inspections matched your current filters.'
                    : 'Run an image inspection first to record history in the SQLite database.'
                }
                action={
                  (search || filterStatus !== 'all' || filterCategory !== 'all' || filterDays !== 'all') && (
                    <Button
                      variant="ghost"
                      className="mt-4"
                      onClick={() => {
                        setSearch('')
                        setFilterStatus('all')
                        setFilterCategory('all')
                        setFilterDays('all')
                      }}
                    >
                      Clear Filters
                    </Button>
                  )
                }
              />
            ) : (
              <div className="overflow-x-auto w-full">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead className="text-[11px] font-semibold tracking-wider text-ink-secondary uppercase bg-surface-subtle border-b border-line-border">
                    <tr>
                      <th className="px-4 py-3">ID</th>
                      <th className="px-4 py-3">Time</th>
                      <th className="px-4 py-3">Category</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3">Defects</th>
                      <th className="px-4 py-3 text-right">Raw Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line-border">
                    {items.map((record) => (
                      <tr
                        key={record.id}
                        onClick={() => setSelectedRecord(record)}
                        className={`cursor-pointer transition-colors hover:bg-surface-base ${
                          selectedRecord?.id === record.id ? 'bg-surface-base' : ''
                        }`}
                      >
                        <td className={`${cellPadding} whitespace-nowrap font-mono text-xs text-ink-primary`}>
                          {record.id}
                        </td>
                        <td className={`${cellPadding} whitespace-nowrap tabular-nums text-xs text-ink-secondary`}>
                          {new Date(record.timestamp).toLocaleString()}
                        </td>
                        <td className={`${cellPadding} whitespace-nowrap font-medium`}>
                          {formatCategoryName(record.category)}
                        </td>
                        <td className={cellPadding}>
                          <Badge
                            variant={
                              record.status === 'PASS'
                                ? 'pass'
                                : record.status === 'UNTHRESHOLDED'
                                  ? 'warning'
                                  : 'fail'
                            }
                          >
                            {record.status}
                          </Badge>
                        </td>
                        <td className={cellPadding}>
                          <DefectBadges defects={record.defect_type} />
                        </td>
                        <td className={`${cellPadding} text-right tabular-nums`}>
                          {record.raw_anomaly_score != null ? record.raw_anomaly_score.toFixed(3) : '-'}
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
            <CardTitle>Inspection Details</CardTitle>
            <CardDescription className="truncate">
              {selectedRecord ? `${selectedRecord.id} (${selectedRecord.filename})` : 'Select a record to view details'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 overflow-y-auto p-5">
            {!selectedRecord ? (
              <EmptyState
                className="h-full border-none bg-transparent"
                icon={ImageIcon}
                title="No inspection selected"
                description="Select a record from the table to view details."
              />
            ) : (
              <div className="space-y-5 text-sm">
                <div
                  className={`p-3.5 rounded-lg flex items-center gap-3 ${
                    selectedRecord.status === 'PASS'
                      ? 'bg-status-pass/10 text-status-pass border border-status-pass/20'
                      : selectedRecord.status === 'UNTHRESHOLDED'
                        ? 'bg-status-warning/10 text-status-warning border border-status-warning/20'
                        : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                  }`}
                >
                  {selectedRecord.status === 'PASS' ? (
                    <CheckCircle className="h-5 w-5 shrink-0" />
                  ) : selectedRecord.status === 'UNTHRESHOLDED' ? (
                    <AlertTriangle className="h-5 w-5 shrink-0" />
                  ) : (
                    <XCircle className="h-5 w-5 shrink-0" />
                  )}
                  <div>
                    <h3 className="font-bold text-base leading-none">{selectedRecord.status}</h3>
                    {selectedRecord.decision_note && (
                      <p className="text-xs mt-1 opacity-90">{selectedRecord.decision_note}</p>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div>
                    <p className="text-ink-secondary uppercase font-medium">Category</p>
                    <p className="font-medium mt-1">{formatCategoryName(selectedRecord.category)}</p>
                  </div>
                  <div>
                    <p className="text-ink-secondary uppercase font-medium">Confidence</p>
                    <p className="font-medium mt-1">
                      {selectedRecord.confidence != null ? `${(selectedRecord.confidence * 100).toFixed(1)}%` : 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-ink-secondary uppercase font-medium">Raw Score</p>
                    <p className="font-medium mt-1">
                      {selectedRecord.raw_anomaly_score != null ? selectedRecord.raw_anomaly_score.toFixed(4) : 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-ink-secondary uppercase font-medium">Threshold</p>
                    <p className="font-medium mt-1">
                      {selectedRecord.threshold != null ? selectedRecord.threshold.toFixed(4) : 'None'}
                    </p>
                  </div>
                  <div className="col-span-2">
                    <p className="text-ink-secondary uppercase font-medium">Calibration Status</p>
                    <p className="font-mono mt-1 break-all">{selectedRecord.calibration_status || 'N/A'}</p>
                  </div>
                  {selectedRecord.yolo_model_id && (
                    <div className="col-span-2">
                      <p className="text-ink-secondary uppercase font-medium">YOLO Seed / Model</p>
                      <p className="font-mono mt-1 break-all">
                        Seed {selectedRecord.yolo_seed ?? '?'} • {selectedRecord.yolo_model_id}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
