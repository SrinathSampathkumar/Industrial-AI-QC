import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'

export type AnalyticsData = {
  empty: boolean
  kpis: {
    total_inspections: number
    pass_count: number
    fail_count: number
    unthresholded_count: number
    pass_rate: number | null
    fail_rate: number | null
    avg_confidence: number | null
    avg_processing_time_s: number | null
    active_categories: number
  }
  daily_trend: Array<{ date: string; pass: number; fail: number; unthresholded: number }>
  defect_distribution: Array<{ defect: string; count: number; percentage: number }>
  category_distribution: Array<{ category: string; count: number; percentage: number }>
  confidence_trend: Array<{ date: string; avg: number }>
  processing_time_trend: Array<{ date: string; avg: number }>
  top_defective_categories: Array<{
    category: string
    fail_count: number
    total_count: number
    failure_percent: number
    avg_confidence: number | null
  }>
  recent_defects: Array<{
    id: string
    category: string
    defect_type: string
    status: string
    timestamp: string
  }>
}

export function useAnalyticsQuery(days: number = 30, category: string = 'all') {
  return useQuery({
    queryKey: ['system', 'analytics', days, category],
    queryFn: async () => {
      const { data } = await apiClient.get<AnalyticsData>('/analytics', {
        params: {
          days,
          category: category !== 'all' ? category : undefined,
        },
      })
      return data
    },
    staleTime: 10_000,
  })
}
