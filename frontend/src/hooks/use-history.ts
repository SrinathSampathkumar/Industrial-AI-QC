import { useQuery } from '@tanstack/react-query'

export type HistoryRecord = {
  id: string
  timestamp: string
  category: string
  status: 'PASS' | 'FAIL'
  defect_type: string | null
  confidence: number | null
  anomaly_score: number | null
  processing_time_s: number | null
  imageUrl?: string
  heatmapUrl?: string
}

const MOCK_HISTORY: HistoryRecord[] = [
  {
    id: 'ins-001',
    timestamp: new Date(Date.now() - 1000 * 60 * 5).toISOString(), // 5 mins ago
    category: 'bottle',
    status: 'PASS',
    defect_type: null,
    confidence: null,
    anomaly_score: 0.12,
    processing_time_s: 0.85,
  },
  {
    id: 'ins-002',
    timestamp: new Date(Date.now() - 1000 * 60 * 25).toISOString(), // 25 mins ago
    category: 'leather',
    status: 'FAIL',
    defect_type: 'cut',
    confidence: 0.94,
    anomaly_score: 1.25,
    processing_time_s: 1.2,
  },
  {
    id: 'ins-003',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 2).toISOString(), // 2 hours ago
    category: 'cable',
    status: 'FAIL',
    defect_type: 'bent_wire',
    confidence: 0.88,
    anomaly_score: 0.95,
    processing_time_s: 1.1,
  },
  {
    id: 'ins-004',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 24).toISOString(), // 1 day ago
    category: 'bottle',
    status: 'PASS',
    defect_type: null,
    confidence: null,
    anomaly_score: 0.25,
    processing_time_s: 0.9,
  },
  {
    id: 'ins-005',
    timestamp: new Date(Date.now() - 1000 * 60 * 60 * 26).toISOString(),
    category: 'metal_nut',
    status: 'FAIL',
    defect_type: 'scratch',
    confidence: 0.91,
    anomaly_score: 0.85,
    processing_time_s: 1.05,
  },
]

export function useHistoryQuery() {
  return useQuery({
    queryKey: ['inspection-history'],
    queryFn: async () => {
      // Simulate network delay
      await new Promise((resolve) => setTimeout(resolve, 600))
      // TODO: Replace with real endpoint call when backend implements GET /history
      // const { data } = await apiClient.get('/history')
      // return data
      return MOCK_HISTORY
    },
    staleTime: 60_000,
  })
}
