import { z } from 'zod'

export const userRoleSchema = z.enum([
  'operator',
  'quality_engineer',
  'supervisor',
  'manager',
  'admin',
])

export type UserRole = z.infer<typeof userRoleSchema>

export const sessionUserSchema = z.object({
  id: z.string(),
  name: z.string(),
  email: z.string().email(),
  role: userRoleSchema,
  assignedLines: z.array(z.string()),
  assignedStation: z.string().optional(),
})

export type SessionUser = z.infer<typeof sessionUserSchema>

export const loginFormSchema = z.object({
  email: z.string().email('Enter a valid work email'),
  password: z.string().min(1, 'Password is required'),
  rememberDevice: z.boolean().optional(),
})

export type LoginFormValues = z.infer<typeof loginFormSchema>

export const healthResponseSchema = z.object({
  status: z.string(),
  pipeline_ready: z.boolean(),
  version: z.string(),
})

export type HealthResponse = z.infer<typeof healthResponseSchema>

export const categoriesResponseSchema = z.object({
  total: z.number(),
  categories: z.record(
    z.string(),
    z.object({
      trained: z.boolean(),
      threshold: z.number(),
    }),
  ),
})

export type CategoriesResponse = z.infer<typeof categoriesResponseSchema>

export const inspectResponseSchema = z.object({
  filename: z.string(),
  category: z.string(),
  status: z.string(),
  verdict: z.string(),
  defect_type: z.string().nullable().optional(),
  confidence: z.number().nullable().optional(),
  anomaly_score: z.number().optional(),
  raw_anomaly_score: z.number().optional(),
  threshold: z.number().optional(),
  processing_time_s: z.number().nullable().optional(),
  yolo_detections: z.array(z.unknown()).optional(),
  report_path: z.string().nullable().optional(),
  heatmap_base64: z.string().nullable().optional(),
})

export type InspectResponse = z.infer<typeof inspectResponseSchema>

export const apiErrorSchema = z.object({
  detail: z.union([z.string(), z.array(z.record(z.string(), z.unknown()))]).optional(),
  error: z.string().optional(),
  message: z.string().optional(),
})

export type ApiErrorBody = z.infer<typeof apiErrorSchema>

export type NormalizedApiError = {
  kind: 'network' | 'validation' | 'unauthorized' | 'server' | 'unknown'
  message: string
  status?: number
}
