import type { HealthResponse } from '@/lib/schemas/api'

export type DerivedSystemStatus = {
  apiBadgeLabel: string
  apiBadgeVariant: 'pass' | 'warning' | 'fail'
  backendReachable: boolean
  apiHealthy: boolean
  pipelineReady: boolean
  yoloReady: boolean
  patchcoreReady: boolean
  gpuAvailable: boolean
  gpuOperational: boolean
  gpuLabel: string
  statusExplanation: string
}

export function deriveSystemStatus(
  health: HealthResponse | undefined,
  options: { isLoading?: boolean; isError?: boolean } = {},
): DerivedSystemStatus {
  if (options.isLoading && !health) {
    return {
      apiBadgeLabel: 'API checking',
      apiBadgeVariant: 'warning',
      backendReachable: false,
      apiHealthy: false,
      pipelineReady: false,
      yoloReady: false,
      patchcoreReady: false,
      gpuAvailable: false,
      gpuOperational: false,
      gpuLabel: 'Checking...',
      statusExplanation: 'Checking FastAPI backend connection...',
    }
  }

  if (options.isError || !health) {
    return {
      apiBadgeLabel: 'Offline',
      apiBadgeVariant: 'fail',
      backendReachable: false,
      apiHealthy: false,
      pipelineReady: false,
      yoloReady: false,
      patchcoreReady: false,
      gpuAvailable: false,
      gpuOperational: false,
      gpuLabel: 'Unavailable (Backend offline)',
      statusExplanation:
        'Cannot reach FastAPI backend at configured endpoint. Start the backend server to run inspections or read live metrics.',
    }
  }

  const pipelineReady = Boolean(health.pipeline_ready)
  const yoloReady = Boolean(health.yolo_ready)
  const patchcoreReady = Boolean(health.patchcore_ready)
  const gpuAvailable = Boolean(health.gpu_available)
  const gpuOperational = Boolean(health.gpu_inference_operational)

  let apiBadgeLabel = 'Not Configured'
  let apiBadgeVariant: 'pass' | 'warning' | 'fail' = 'warning'
  if (pipelineReady) {
    apiBadgeLabel = health.benchmark_demo_mode ? 'Demo Ready' : 'API Ready'
    apiBadgeVariant = 'pass'
  } else if (health.status === 'fail_closed_unconfigured') {
    apiBadgeLabel = 'Not Configured'
    apiBadgeVariant = 'warning'
  } else {
    apiBadgeLabel = 'Unavailable'
    apiBadgeVariant = 'fail'
  }

  const gpuLabel = gpuOperational
    ? `Operational (${health.gpu_device_name || 'CUDA'})`
    : gpuAvailable
      ? 'CUDA detected (CPU fallback active)'
      : 'CPU Mode (No CUDA GPU)'

  const statusExplanation = pipelineReady
    ? health.benchmark_disclosure || 'Inference services and registered models are ready.'
    : health.detail || 'Backend is reachable, but inference models are not configured.'

  return {
    apiBadgeLabel,
    apiBadgeVariant,
    backendReachable: health.backend_reachable ?? true,
    apiHealthy: Boolean(health.api_healthy ?? true),
    pipelineReady,
    yoloReady,
    patchcoreReady,
    gpuAvailable,
    gpuOperational,
    gpuLabel,
    statusExplanation,
  }
}
