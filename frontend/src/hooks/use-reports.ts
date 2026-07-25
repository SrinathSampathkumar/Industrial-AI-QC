import { useQuery } from '@tanstack/react-query'

export type ReportRecord = {
  id: string
  timestamp: string
  category: string
  status: 'PASS' | 'FAIL'
  defect_type: string | null
  confidence: number | null
  anomaly_score: number | null
  raw_anomaly_score: number | null
  threshold: number
  processing_time_s: number
  imageUrl?: string
  heatmapUrl?: string
  reportUrl?: string
}

const MOCK_REPORTS: ReportRecord[] = [
  {
    id: 'rep-001',
    timestamp: new Date(Date.now() - 1000 * 60 * 15).toISOString(),
    category: 'bottle',
    status: 'PASS',
    defect_type: null,
    confidence: null,
    anomaly_score: 0.15,
    raw_anomaly_score: 0.1,
    threshold: 0.32,
    processing_time_s: 0.85,
  },
  {
    id: 'rep-002',
    timestamp: new Date(Date.now() - 1000 * 60 * 45).toISOString(),
    category: 'leather',
    status: 'FAIL',
    defect_type: 'cut',
    confidence: 0.95,
    anomaly_score: 1.15,
    raw_anomaly_score: 1.2,
    threshold: 0.35,
    processing_time_s: 1.25,
  },
  {
    id: 'rep-003',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 3).toISOString(),
    category: 'cable',
    status: 'FAIL',
    defect_type: 'bent_wire',
    confidence: 0.89,
    anomaly_score: 0.98,
    raw_anomaly_score: 1.05,
    threshold: 0.49,
    processing_time_s: 1.15,
  },
  {
    id: 'rep-004',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 5).toISOString(),
    category: 'bottle',
    status: 'PASS',
    defect_type: null,
    confidence: null,
    anomaly_score: 0.22,
    raw_anomaly_score: 0.15,
    threshold: 0.32,
    processing_time_s: 0.92,
  },
  {
    id: 'rep-005',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 24).toISOString(),
    category: 'metal_nut',
    status: 'FAIL',
    defect_type: 'scratch',
    confidence: 0.92,
    anomaly_score: 0.88,
    raw_anomaly_score: 0.9,
    threshold: 0.43,
    processing_time_s: 1.05,
  },
]

export function useReportsQuery() {
  return useQuery({
    queryKey: ['reports-history'],
    queryFn: async () => {
      await new Promise((resolve) => setTimeout(resolve, 600))
      // TODO: Replace with real endpoint call when backend implements GET /reports
      // const { data } = await apiClient.get('/reports')
      // return data
      return MOCK_REPORTS
    },
    staleTime: 60_000,
  })
}
