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
  backend_reachable: z.boolean().optional(),
  api_healthy: z.boolean().optional(),
  pipeline_ready: z.boolean(),
  yolo_ready: z.boolean().optional(),
  patchcore_ready: z.boolean().optional(),
  gpu_available: z.boolean().optional(),
  gpu_inference_operational: z.boolean().optional(),
  gpu_device_name: z.string().nullable().optional(),
  free_vram_mb: z.number().nullable().optional(),
  selected_model_loaded: z.array(z.string()).optional(),
  runtime_mode: z.string().optional(),
  benchmark_demo_mode: z.boolean().optional(),
  benchmark_disclosure: z.string().nullable().optional(),
  auth_mode: z.string().optional(),
  protocol: z.string().nullable().optional(),
  detail: z.string().nullable().optional(),
  max_upload_bytes: z.number().optional(),
  version: z.string(),
})

export type HealthResponse = z.infer<typeof healthResponseSchema>

export const categoryInfoSchema = z.object({
  available: z.boolean(),
  trained: z.boolean(),
  calibration_status: z.string(),
  threshold: z.number().nullable(),
  threshold_artifact_id: z.string().nullable().optional(),
  model_id: z.string().nullable().optional(),
  protocol: z.string().nullable().optional(),
  protocols_available: z.array(z.string()).optional(),
})

export type CategoryInfo = z.infer<typeof categoryInfoSchema>

export const categoriesResponseSchema = z.object({
  runtime_mode: z.string().optional(),
  protocol: z.string().nullable().optional(),
  benchmark_demo_mode: z.boolean().optional(),
  total: z.number(),
  available_count: z.number().optional(),
  categories: z.record(z.string(), categoryInfoSchema),
})

export type CategoriesResponse = z.infer<typeof categoriesResponseSchema>

export const yoloModelInfoSchema = z.object({
  model_id: z.string(),
  category: z.string(),
  num_classes: z.number().nullable().optional(),
  training_seed: z.union([z.number(), z.string()]).nullable().optional(),
  split_protocol: z.string(),
  artifact_eligibility: z.string(),
  clean_research_eligible: z.boolean(),
  available_for_demo: z.boolean().optional(),
})

export const modelsResponseSchema = z.object({
  runtime_mode: z.string(),
  benchmark_demo_mode: z.boolean().optional(),
  yolo_models: z.array(yoloModelInfoSchema),
  patchcore_protocols: z.array(
    z.object({
      protocol: z.string(),
      label: z.string(),
      threshold_free_only: z.boolean(),
    }),
  ),
})

export type ModelsResponse = z.infer<typeof modelsResponseSchema>

export const yoloDetectionSchema = z.object({
  class_id: z.number().optional(),
  class: z.string(),
  defect: z.string().optional(),
  confidence: z.number(),
  area: z.number().optional(),
  bbox: z.array(z.number()),
})

export type YoloDetection = z.infer<typeof yoloDetectionSchema>

export const inspectResponseSchema = z.object({
  id: z.string().optional(),
  timestamp: z.string().optional(),
  filename: z.string(),
  category: z.string(),
  status: z.string(),
  defect_type: z.string().nullable().optional(),
  confidence: z.number().nullable().optional(),
  anomaly_score: z.number().nullable().optional(),
  raw_anomaly_score: z.number().nullable().optional(),
  threshold: z.number().nullable().optional(),
  calibration_status: z.string().nullable().optional(),
  decision_note: z.string().nullable().optional(),
  processing_time_s: z.number().nullable().optional(),
  yolo_detections: z.array(yoloDetectionSchema).optional(),
  report_path: z.string().nullable().optional(),
  heatmap_base64: z.string().nullable().optional(),
  runtime_mode: z.string().nullable().optional(),
  benchmark_demo_mode: z.boolean().optional(),
  benchmark_disclosure: z.string().nullable().optional(),
  protocol: z.string().nullable().optional(),
  patchcore_protocol: z.string().nullable().optional(),
  patchcore_model_id: z.string().nullable().optional(),
  yolo_model_id: z.string().nullable().optional(),
  yolo_seed: z.number().nullable().optional(),
  calibration_artifact_id: z.string().nullable().optional(),
  device: z.string().nullable().optional(),
  yolo_provenance: z
    .object({
      model_id: z.string().nullable().optional(),
      training_seed: z.number().nullable().optional(),
      checkpoint_sha256: z.string().nullable().optional(),
      protocol: z.string().nullable().optional(),
      device: z.string().nullable().optional(),
      detection_count: z.number().optional(),
      processing_time_s: z.number().optional(),
      inference_status: z.string().optional(),
    })
    .nullable()
    .optional(),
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
