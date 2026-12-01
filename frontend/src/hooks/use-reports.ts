import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import type { YoloDetection } from '@/lib/schemas/api'

export type ReportRecord = {
  id: string
  timestamp: string
  filename: string
  category: string
  status: 'PASS' | 'FAIL' | 'UNTHRESHOLDED'
  runtime_mode?: string | null
  protocol?: string | null
  patchcore_protocol?: string | null
  patchcore_model_id?: string | null
  yolo_model_id?: string | null
  yolo_seed?: number | null
  defect_type: string | null
  confidence: number | null
  raw_anomaly_score: number | null
  threshold: number | null
  calibration_status?: string | null
  calibration_artifact_id?: string | null
  processing_time_s: number
  device?: string | null
  benchmark_demo_mode?: boolean
  yolo_detections?: YoloDetection[]
  decision_note?: string | null
  heatmap_base64?: string | null
}

export type ReportsResponse = {
  total: number
  page: number
  page_size: number
  items: ReportRecord[]
}

export function useReportsQuery(params?: {
  search?: string
  category?: string
  status?: string
  days?: number
  page?: number
  pageSize?: number
}) {
  return useQuery({
    queryKey: ['reports-history', params ?? {}],
    queryFn: async () => {
      const { data } = await apiClient.get<ReportsResponse>('/reports', {
        params: {
          search: params?.search || undefined,
          category: params?.category && params.category !== 'all' ? params.category : undefined,
          status: params?.status && params.status !== 'all' ? params.status : undefined,
          days: params?.days,
          page: params?.page ?? 1,
          page_size: params?.pageSize ?? 50,
        },
      })
      return data
    },
    staleTime: 10_000,
  })
}

export async function fetchReportMarkdown(reportId: string): Promise<string> {
  const { data } = await apiClient.get<string>(`/reports/${encodeURIComponent(reportId)}/markdown`, {
    responseType: 'text',
  })
  return data
}
