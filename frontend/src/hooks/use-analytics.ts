import { useQuery } from '@tanstack/react-query'

export type AnalyticsData = {
  kpis: {
    totalInspections: number
    passRate: number
    failRate: number
    avgConfidence: number
    avgProcessingTime: number
    activeCategories: number
  }
  charts: {
    passFail: { pass: number; fail: number }
    dailyTrend: Array<{ date: string; pass: number; fail: number }>
    defectDistribution: Array<{ defect: string; count: number; percentage: number }>
    categoryDistribution: Array<{ category: string; count: number; percentage: number }>
    confidenceTrend: Array<{ date: string; avg: number }>
    processingTimeTrend: Array<{ date: string; avg: number }>
  }
  tables: {
    topDefectiveCategories: Array<{
      category: string
      failCount: number
      failurePercent: number
      avgConfidence: number
    }>
    mostCommonDefects: Array<{
      defect: string
      count: number
      category: string
    }>
  }
}

const MOCK_ANALYTICS: AnalyticsData = {
  kpis: {
    totalInspections: 12450,
    passRate: 96.5,
    failRate: 3.5,
    avgConfidence: 0.94,
    avgProcessingTime: 1.12,
    activeCategories: 15,
  },
  charts: {
    passFail: { pass: 12014, fail: 436 },
    dailyTrend: Array.from({ length: 7 }).map((_, i) => {
      const d = new Date()
      d.setDate(d.getDate() - (6 - i))
      return {
        date: d.toLocaleDateString('en-US', { weekday: 'short' }),
        pass: Math.floor(1500 + Math.random() * 500),
        fail: Math.floor(20 + Math.random() * 60),
      }
    }),
    defectDistribution: [
      { defect: 'scratch', count: 185, percentage: 42.4 },
      { defect: 'cut', count: 95, percentage: 21.8 },
      { defect: 'bent_wire', count: 76, percentage: 17.4 },
      { defect: 'broken_large', count: 45, percentage: 10.3 },
      { defect: 'other', count: 35, percentage: 8.1 },
    ],
    categoryDistribution: [
      { category: 'bottle', count: 4500, percentage: 36.1 },
      { category: 'leather', count: 3200, percentage: 25.7 },
      { category: 'cable', count: 2100, percentage: 16.9 },
      { category: 'metal_nut', count: 1800, percentage: 14.5 },
      { category: 'other', count: 850, percentage: 6.8 },
    ],
    confidenceTrend: Array.from({ length: 7 }).map((_, i) => {
      const d = new Date()
      d.setDate(d.getDate() - (6 - i))
      return {
        date: d.toLocaleDateString('en-US', { weekday: 'short' }),
        avg: 0.9 + Math.random() * 0.08,
      }
    }),
    processingTimeTrend: Array.from({ length: 7 }).map((_, i) => {
      const d = new Date()
      d.setDate(d.getDate() - (6 - i))
      return {
        date: d.toLocaleDateString('en-US', { weekday: 'short' }),
        avg: 1.0 + Math.random() * 0.3,
      }
    }),
  },
  tables: {
    topDefectiveCategories: [
      { category: 'leather', failCount: 154, failurePercent: 4.8, avgConfidence: 0.91 },
      { category: 'cable', failCount: 98, failurePercent: 4.6, avgConfidence: 0.88 },
      { category: 'metal_nut', failCount: 82, failurePercent: 4.5, avgConfidence: 0.93 },
      { category: 'bottle', failCount: 65, failurePercent: 1.4, avgConfidence: 0.96 },
    ],
    mostCommonDefects: [
      { defect: 'scratch', count: 185, category: 'metal_nut / bottle' },
      { defect: 'cut', count: 95, category: 'leather' },
      { defect: 'bent_wire', count: 76, category: 'cable' },
      { defect: 'broken_large', count: 45, category: 'bottle' },
    ],
  },
}

export function useAnalyticsQuery() {
  return useQuery({
    queryKey: ['system', 'analytics'],
    queryFn: async () => {
      await new Promise((resolve) => setTimeout(resolve, 800))
      // TODO: Replace with real endpoint call when backend implements GET /analytics
      // const { data } = await apiClient.get('/analytics')
      // return data
      return MOCK_ANALYTICS
    },
    staleTime: 60_000,
  })
}
