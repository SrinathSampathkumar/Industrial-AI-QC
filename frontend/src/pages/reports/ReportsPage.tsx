import React, { useState, useMemo } from 'react'
import { Search, Filter, CheckCircle, XCircle, FileText, Download, Image as ImageIcon } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'

import { useReportsQuery, type ReportRecord } from '@/hooks/use-reports'
import { useCategoriesQuery } from '@/hooks/use-system'
import { useSettingsStore } from '@/store/settings'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { DefectBadges } from '@/components/ui/defect-badges'
import { formatCategoryName } from '@/lib/utils'

export function ReportsPage() {
  const { data: reportsData, isLoading: isLoadingReports, isError: isReportsError, error: reportsError } = useReportsQuery()
  const { data: categoriesData } = useCategoriesQuery()

  const [search, setSearch] = useState('')
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterCategory, setFilterCategory] = useState<string>('all')
  const [filterDate, setFilterDate] = useState<string>('all')
  
  const { settings } = useSettingsStore()
  const cellPadding = settings.compactMode ? 'px-4 py-1.5' : 'px-4 py-3'
  
  const [selectedReport, setSelectedReport] = useState<ReportRecord | null>(null)

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []

  const filteredReports = useMemo(() => {
    if (!reportsData) return []
    return reportsData.filter((report) => {
      // Status filter
      if (filterStatus !== 'all' && report.status !== filterStatus.toUpperCase()) return false
      // Category filter
      if (filterCategory !== 'all' && report.category !== filterCategory) return false
      // Date filter
      if (filterDate !== 'all') {
        const reportDate = new Date(report.timestamp)
        const now = new Date()
        const diffHours = (now.getTime() - reportDate.getTime()) / (1000 * 60 * 60)
        
        if (filterDate === 'today' && diffHours > 24) return false
        if (filterDate === 'week' && diffHours > 24 * 7) return false
      }
      // Search
      if (search) {
        const s = search.toLowerCase()
        const matchCategory = report.category.toLowerCase().includes(s)
        const matchDefect = report.defect_type?.toLowerCase().includes(s)
        if (!matchCategory && !matchDefect && !report.id.toLowerCase().includes(s)) return false
      }
      return true
    })
  }, [reportsData, filterStatus, filterCategory, filterDate, search])

  React.useEffect(() => {
    if (filteredReports.length > 0 && !selectedReport) {
      setSelectedReport(filteredReports[0])
    }
  }, [filteredReports, selectedReport])

  const handleDownloadJSON = () => {
    if (!selectedReport) return
    const blob = new Blob([JSON.stringify(selectedReport, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `report-${selectedReport.id}.json`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  const handleDownloadCSV = () => {
    if (!selectedReport) return
    const headers = ['id', 'timestamp', 'category', 'status', 'defect_type', 'confidence', 'anomaly_score', 'processing_time_s']
    const row = [
      selectedReport.id,
      selectedReport.timestamp,
      selectedReport.category,
      selectedReport.status,
      selectedReport.defect_type || '',
      selectedReport.confidence || '',
      selectedReport.anomaly_score || '',
      selectedReport.processing_time_s
    ]
    const csvContent = headers.join(',') + '\n' + row.join(',')
    const blob = new Blob([csvContent], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `report-${selectedReport.id}.csv`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  const handleDownloadMarkdown = () => {
    if (!selectedReport) return
    const mdContent = `# Inspection Report: ${selectedReport.id}\nDate: ${new Date(selectedReport.timestamp).toLocaleString()}\nCategory: ${selectedReport.category.charAt(0).toUpperCase() + selectedReport.category.slice(1)}\nStatus: ${selectedReport.status}\n\n## Results\n- **Detected Defects**: ${selectedReport.defect_type ? selectedReport.defect_type : 'None'}\n- **Confidence**: ${selectedReport.confidence ? (selectedReport.confidence * 100).toFixed(1) + '%' : 'N/A'}\n- **Anomaly Score**: ${selectedReport.anomaly_score?.toFixed(3) || 'N/A'}\n- **Processing Time**: ${selectedReport.processing_time_s.toFixed(2)}s\n`
    const blob = new Blob([mdContent], { type: 'text/markdown' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `report-${selectedReport.id}.md`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6 h-full flex flex-col">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Reports</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Detailed inspection reports, performance metrics, and data exports.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3 xl:grid-cols-4 flex-1 min-h-[600px]">
        {/* Left Side: Table & Filters */}
        <Card className="lg:col-span-2 xl:col-span-3 flex flex-col h-full">
          <CardHeader className="pb-4">
            <div className="flex flex-col xl:flex-row gap-4 items-start xl:items-center justify-between">
              <CardTitle>Inspection Reports</CardTitle>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative w-full sm:w-48">
                  <Search className="absolute left-3 top-2.5 h-4 w-4 text-ink-secondary" />
                  <Input 
                    type="search" 
                    placeholder="Search ID or defect..." 
                    className="pl-9 bg-surface-base h-9 text-sm transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:outline-none"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                  />
                </div>
                <select 
                  className="h-9 rounded-md border border-line-border bg-surface-base px-3 py-1 text-sm text-ink-primary transition-colors focus-visible:ring-2 focus-visible:ring-accent-industrial focus-visible:outline-none"
                  value={filterDate}
                  onChange={(e) => setFilterDate(e.target.value)}
                >
                  <option value="all">All Dates</option>
                  <option value="today">Last 24 Hours</option>
                  <option value="week">Last 7 Days</option>
                </select>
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
            {isLoadingReports ? (
              <div className="p-6 space-y-4">
                {[...Array(6)].map((_, i) => (
                  <Skeleton key={i} className="h-12 w-full" />
                ))}
              </div>
            ) : isReportsError ? (
              <ErrorState 
                className="h-full min-h-[300px] border-none bg-transparent"
                title="Failed to load reports"
                error={reportsError as Error}
              />
            ) : filteredReports.length === 0 ? (
              <EmptyState 
                className="h-full min-h-[300px] border-none bg-transparent"
                icon={Filter}
                title="No reports found"
                description="Try adjusting your search or filters."
                action={
                  (search || filterStatus !== 'all' || filterCategory !== 'all' || filterDate !== 'all') && (
                    <Button 
                      variant="ghost" 
                      className="mt-4" 
                      onClick={() => {
                        setSearch('')
                        setFilterStatus('all')
                        setFilterCategory('all')
                        setFilterDate('all')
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
                      <th className="px-4 py-3 text-left">Report ID</th>
                      <th className="px-4 py-3 text-left">Timestamp</th>
                      <th className="px-4 py-3 text-left">Category</th>
                      <th className="px-4 py-3 text-left">Status</th>
                      <th className="px-4 py-3 text-left">Detected Defects</th>
                      <th className="px-4 py-3 text-right">Anomaly Score</th>
                      <th className="px-4 py-3 text-right">Confidence</th>
                      <th className="px-4 py-3 text-right">Proc. Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line-border">
                    {filteredReports.map((report) => (
                      <tr 
                        key={report.id} 
                        onClick={() => setSelectedReport(report)}
                        className={`cursor-pointer transition-colors duration-150 hover:bg-surface-base ${
                          selectedReport?.id === report.id ? 'bg-surface-base' : ''
                        }`}
                      >
                        <td className={`${cellPadding} whitespace-nowrap font-medium text-brand-primary`}>
                          {report.id}
                        </td>
                        <td className={`${cellPadding} whitespace-nowrap tabular-nums text-ink-secondary`}>
                          {new Date(report.timestamp).toLocaleString()}
                        </td>
                        <td className={`${cellPadding} font-medium capitalize`}>
                          {formatCategoryName(report.category)}
                        </td>
                        <td className={cellPadding}>
                          <Badge variant={report.status === 'PASS' ? 'pass' : 'fail'}>
                            {report.status}
                          </Badge>
                        </td>
                        <td className={cellPadding}>
                          <DefectBadges defects={report.defect_type} />
                        </td>
                        <td className={`${cellPadding} text-right tabular-nums`}>
                          {report.anomaly_score?.toFixed(3) || '-'}
                        </td>
                        <td className={`${cellPadding} text-right tabular-nums`}>
                          {report.confidence ? `${(report.confidence * 100).toFixed(1)}%` : '-'}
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

        {/* Right Side: Detail Panel */}
        <Card className="h-full flex flex-col">
          <CardHeader className="border-b border-line-border bg-surface-subtle">
            <CardTitle>Report Details</CardTitle>
            <CardDescription>
              {selectedReport ? selectedReport.id : 'Select a report to view details'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 overflow-y-auto p-5">
            {!selectedReport ? (
              <EmptyState 
                className="h-full border-none bg-transparent"
                icon={FileText}
                title="No report selected"
                description="Select a report from the table to view details."
              />
            ) : (
              <div className="space-y-6">
                <div className={`p-4 rounded-lg flex items-center gap-3 ${
                  selectedReport.status === 'PASS' 
                    ? 'bg-status-pass/10 text-status-pass border border-status-pass/20' 
                    : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                }`}>
                  {selectedReport.status === 'PASS' ? (
                    <CheckCircle className="h-6 w-6" />
                  ) : (
                    <XCircle className="h-6 w-6" />
                  )}
                  <div>
                    <h3 className="font-bold text-lg leading-none">{selectedReport.status}</h3>
                    {selectedReport.defect_type ? (
                      <div className="mt-2">
                        <DefectBadges defects={selectedReport.defect_type} />
                      </div>
                    ) : (
                      <p className="text-sm mt-1 opacity-90 font-medium">No defects detected</p>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-y-4 gap-x-3 text-sm">
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Category</p>
                    <p className="font-medium mt-1">{formatCategoryName(selectedReport.category)}</p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Timestamp</p>
                    <p className="font-medium mt-1">{new Date(selectedReport.timestamp).toLocaleTimeString()}</p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Anomaly Score</p>
                    <p className="font-medium mt-1 text-ink-primary">
                      {selectedReport.anomaly_score?.toFixed(3) || 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Threshold</p>
                    <p className="font-medium mt-1 text-ink-secondary">
                      {selectedReport.threshold?.toFixed(3) || 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Confidence</p>
                    <p className="font-medium mt-1">
                      {selectedReport.confidence ? `${(selectedReport.confidence * 100).toFixed(1)}%` : 'N/A'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-ink-secondary uppercase font-medium">Processing Time</p>
                    <p className="font-medium mt-1 text-ink-secondary">
                      {selectedReport.processing_time_s.toFixed(2)}s
                    </p>
                  </div>
                </div>

                <div className="space-y-3">
                  <p className="text-sm font-medium border-t border-line-border pt-4">Visual Inspection</p>
                  <div className="grid grid-cols-1 gap-4">
                    <div className="bg-surface-subtle rounded-md border border-line-border aspect-video flex items-center justify-center relative overflow-hidden">
                      {selectedReport.imageUrl ? (
                        <img src={selectedReport.imageUrl} alt="Original" className="w-full h-full object-cover" />
                      ) : (
                        <div className="text-center text-ink-secondary p-4">
                          <ImageIcon className="h-8 w-8 mx-auto mb-2 opacity-50" />
                          <span className="text-xs">Original image not available in mock data.</span>
                        </div>
                      )}
                      <div className="absolute top-2 left-2 px-2 py-1 bg-black/60 text-white text-[10px] uppercase font-bold rounded">Original</div>
                    </div>
                    
                    {selectedReport.status === 'FAIL' && (
                      <div className="bg-surface-subtle rounded-md border border-line-border aspect-video flex items-center justify-center relative overflow-hidden">
                        {selectedReport.heatmapUrl ? (
                          <img src={selectedReport.heatmapUrl} alt="Heatmap" className="w-full h-full object-cover" />
                        ) : (
                          <div className="text-center text-ink-secondary p-4">
                            <ImageIcon className="h-8 w-8 mx-auto mb-2 opacity-50" />
                            <span className="text-xs">Heatmap not available in mock data.</span>
                          </div>
                        )}
                        <div className="absolute top-2 left-2 px-2 py-1 bg-status-fail/80 text-white text-[10px] uppercase font-bold rounded">Heatmap</div>
                      </div>
                    )}
                  </div>
                </div>

                <div className="border-t border-line-border pt-4 space-y-2">
                  <p className="text-sm font-medium mb-3">Export & Actions</p>
                  <Button variant="secondary" className="w-full justify-start" onClick={handleDownloadMarkdown}>
                    <Download className="mr-2 h-4 w-4" />
                    Download Markdown Report
                  </Button>
                  <div className="grid grid-cols-2 gap-2">
                    <Button variant="secondary" className="w-full text-xs" onClick={handleDownloadJSON}>
                      <Download className="mr-2 h-3 w-3" />
                      JSON
                    </Button>
                    <Button variant="secondary" className="w-full text-xs" onClick={handleDownloadCSV}>
                      <Download className="mr-2 h-3 w-3" />
                      CSV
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
