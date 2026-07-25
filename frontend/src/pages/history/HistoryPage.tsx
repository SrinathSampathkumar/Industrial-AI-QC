import React, { useState, useMemo } from 'react'
import { Search, Filter, XCircle, CheckCircle, Image as ImageIcon } from 'lucide-react'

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
  const { data: historyData, isLoading: isLoadingHistory, isError: isHistoryError, error: historyError } = useHistoryQuery()
  const { data: categoriesData } = useCategoriesQuery()

  const [search, setSearch] = useState('')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterCategory, setFilterCategory] = useState<string>('all')
  
  const { settings } = useSettingsStore()
  const cellPadding = settings.compactMode ? 'px-6 py-2' : 'px-6 py-4'
  
  const [selectedRecord, setSelectedRecord] = useState<HistoryRecord | null>(null)

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  const filteredHistory = useMemo(() => {
    if (!historyData) return []
    return historyData.filter((record) => {
      // Status filter
      if (filterStatus !== 'all' && record.status !== filterStatus.toUpperCase()) return false
      // Category filter
      if (filterCategory !== 'all' && record.category !== filterCategory) return false
      // Search (by defect type or category)
      if (search) {
        const s = search.toLowerCase()
        const matchCategory = record.category.toLowerCase().includes(s)
        const matchDefect = record.defect_type?.toLowerCase().includes(s)
        if (!matchCategory && !matchDefect) return false
      }
      return true
    })
  }, [historyData, filterStatus, filterCategory, search])

  // Select first record by default when loaded
  React.useEffect(() => {
    if (filteredHistory.length > 0 && !selectedRecord) {
      setSelectedRecord(filteredHistory[0])
    }
  }, [filteredHistory, selectedRecord])

  return (
    <div className="space-y-6 h-full flex flex-col">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Inspection History</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Review past inspections, filter by category or status, and view detailed anomaly reports.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-3 flex-1 min-h-[500px]">
        {/* Left Side: Table & Filters */}
        <Card className="md:col-span-2 flex flex-col h-full">
          <CardHeader className="pb-4">
            <div className="flex flex-col sm:flex-row gap-4 items-start sm:items-center justify-between">
              <CardTitle>Inspections</CardTitle>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative w-full sm:w-64">
                  <Search className="absolute left-3 top-2.5 h-4 w-4 text-ink-secondary" />
                  <Input 
                    type="search" 
                    placeholder="Search by defect..." 
                    className="pl-9 bg-surface-base h-9 text-sm transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:outline-none"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                  />
                </div>
                <select 
                  className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:outline-none"
                  value={filterStatus}
                  onChange={(e) => setFilterStatus(e.target.value)}
                >
                  <option value="all">All Status</option>
                  <option value="pass">Pass</option>
                  <option value="fail">Fail</option>
                </select>
                <select 
                  className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:outline-none"
                  value={filterCategory}
                  onChange={(e) => setFilterCategory(e.target.value)}
                >
                  <option value="all">All Categories</option>
                  {categories.map((cat) => (
                    <option key={cat} value={cat}>{formatCategoryName(cat)}</option>
                  ))}
                </select>
              </div>
            </div>
          </CardHeader>
          <CardContent className="flex-1 p-0 overflow-auto border-t border-line-border">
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
            ) : filteredHistory.length === 0 ? (
              <EmptyState 
                className="h-full min-h-[300px] border-none bg-transparent"
                icon={Filter}
                title="No records found"
                description="Try adjusting your search or filters."
                action={
                  (search || filterStatus !== 'all' || filterCategory !== 'all') && (
                    <Button 
                      variant="ghost" 
                      className="mt-4" 
                      onClick={() => {
                        setSearch('')
                        setFilterStatus('all')
                        setFilterCategory('all')
                      }}
                    >
                      Clear Filters
                    </Button>
                  )
                }
              />
            ) : (
              <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-[11px] font-semibold tracking-wider text-ink-secondary uppercase bg-surface-subtle sticky top-0 z-10 border-y border-line-border">
                  <tr>
                    <th className="px-6 py-3 text-left">ID</th>
                    <th className="px-6 py-3 text-left">Timestamp</th>
                    <th className="px-6 py-3 text-left">Category</th>
                    <th className="px-6 py-3 text-left">Status</th>
                    <th className="px-6 py-3 text-left">Detected Defects</th>
                    <th className="px-6 py-3 text-right">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line-border">
                  {filteredHistory.map((record) => (
                    <tr 
                      key={record.id} 
                      onClick={() => setSelectedRecord(record)}
                      className={`cursor-pointer transition-colors duration-150 hover:bg-surface-base ${
                        selectedRecord?.id === record.id ? 'bg-surface-base' : ''
                      }`}
                    >
                      <td className={`${cellPadding} whitespace-nowrap font-medium text-brand-primary`}>
                        {record.id}
                      </td>
                      <td className={`${cellPadding} whitespace-nowrap tabular-nums text-ink-secondary`}>
                        {new Date(record.timestamp).toLocaleString()}
                      </td>
                      <td className={`${cellPadding} font-medium capitalize`}>
                        {formatCategoryName(record.category)}
                      </td>
                      <td className={cellPadding}>
                        <Badge variant={record.status === 'PASS' ? 'pass' : 'fail'}>
                          {record.status}
                        </Badge>
                      </td>
                      <td className={cellPadding}>
                        <DefectBadges defects={record.defect_type} />
                      </td>
                      <td className={`${cellPadding} text-right tabular-nums`}>
                        {record.confidence ? `${(record.confidence * 100).toFixed(1)}%` : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Right Side: Detail Panel */}
        <Card className="h-full flex flex-col">
          <CardHeader className="border-b border-line-border bg-surface-subtle">
            <CardTitle>Inspection Details</CardTitle>
            <CardDescription>
              {selectedRecord ? `ID: ${selectedRecord.id}` : 'Select a record to view details'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 overflow-y-auto p-6">
            {!selectedRecord ? (
              <EmptyState 
                className="h-full border-none bg-transparent"
                icon={ImageIcon}
                title="No inspection selected"
                description="Select a record from the table to view details."
              />
            ) : (
              <div className="space-y-6">
                <div className={`p-4 rounded-lg flex items-center gap-3 ${
                  selectedRecord.status === 'PASS' 
                    ? 'bg-status-pass/10 text-status-pass border border-status-pass/20' 
                    : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                }`}>
                  {selectedRecord.status === 'PASS' ? (
                    <CheckCircle className="h-6 w-6" />
                  ) : (
                    <XCircle className="h-6 w-6" />
                  )}
                  <div>
                    <h3 className="font-bold text-lg leading-none">{selectedRecord.status}</h3>
                    <p className="text-sm mt-1 opacity-90">
                      {selectedRecord.status === 'PASS' ? 'No anomalies detected.' : 'Defect detected.'}
                    </p>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-y-4 gap-x-2 text-sm">
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Category</p>
                    <p className="font-medium mt-1">{formatCategoryName(selectedRecord.category)}</p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Detected Defects</p>
                    <div className="mt-1">
                      <DefectBadges defects={selectedRecord.defect_type} />
                    </div>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Confidence</p>
                    <p className="font-medium mt-1">
                      {selectedRecord.confidence ? `${(selectedRecord.confidence * 100).toFixed(1)}%` : 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Anomaly Score</p>
                    <p className="font-medium mt-1 text-ink-primary">
                      {selectedRecord.anomaly_score?.toFixed(2) || 'N/A'}
                    </p>
                  </div>
                </div>

                <div className="space-y-3">
                  <p className="text-sm font-medium">Visuals</p>
                  <div className="grid grid-cols-1 gap-4">
                    <div className="bg-surface-subtle rounded-md border border-line-border aspect-video flex items-center justify-center relative overflow-hidden">
                      {selectedRecord.imageUrl ? (
                        <img src={selectedRecord.imageUrl} alt="Original" className="w-full h-full object-cover" />
                      ) : (
                        <div className="text-center text-ink-secondary p-4">
                          <ImageIcon className="h-8 w-8 mx-auto mb-2 opacity-50" />
                          <span className="text-xs">Original image not available for mocked data.</span>
                        </div>
                      )}
                      <div className="absolute top-2 left-2 px-2 py-1 bg-black/60 text-white text-[10px] uppercase font-bold rounded">Original</div>
                    </div>
                    {selectedRecord.status === 'FAIL' && (
                      <div className="bg-surface-subtle rounded-md border border-line-border aspect-video flex items-center justify-center relative overflow-hidden">
                        {selectedRecord.heatmapUrl ? (
                          <img src={selectedRecord.heatmapUrl} alt="Heatmap" className="w-full h-full object-cover" />
                        ) : (
                          <div className="text-center text-ink-secondary p-4">
                            <ImageIcon className="h-8 w-8 mx-auto mb-2 opacity-50" />
                            <span className="text-xs">Heatmap not available for mocked data.</span>
                          </div>
                        )}
                        <div className="absolute top-2 left-2 px-2 py-1 bg-status-fail/80 text-white text-[10px] uppercase font-bold rounded">Heatmap</div>
                      </div>
                    )}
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
