import React, { useState, useRef, useEffect, useMemo } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { UploadCloud, CheckCircle, XCircle, AlertTriangle, Image as ImageIcon, Loader2, Info } from 'lucide-react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { apiClient } from '@/lib/api-client'
import { inspectResponseSchema } from '@/lib/schemas/api'
import { useHealthQuery, useCategoriesQuery, useModelsQuery } from '@/hooks/use-system'
import { deriveSystemStatus } from '@/lib/status-helpers'
import { DEFAULT_MAX_UPLOAD_BYTES, validateUploadFile } from '@/lib/upload-validation'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { InferenceProgress } from '@/components/inspect/InferenceProgress'
import { HeatmapViewer } from '@/components/inspect/HeatmapViewer'
import { BoundingBoxOverlay } from '@/components/inspect/BoundingBoxOverlay'
import { DefectBadges } from '@/components/ui/defect-badges'
import { formatCategoryName } from '@/lib/utils'

const PROTOCOL_A2 = 'PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE'
const PROTOCOL_A1 = 'PROTOCOL_A1_STANDARD_MVTEC_REFERENCE'

export function InspectPage() {
  const queryClient = useQueryClient()
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [imageDims, setImageDims] = useState<{ w: number; h: number } | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [category, setCategory] = useState<string>('')
  const [patchcoreProtocol, setPatchcoreProtocol] = useState<string>(PROTOCOL_A2)
  const [yoloModelId, setYoloModelId] = useState<string>('')
  const [isDragging, setIsDragging] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const { data: healthData, isLoading: isHealthLoading, isError: isHealthError } = useHealthQuery()
  const { data: categoriesData, isLoading: isLoadingCategories, isError: isCategoriesError } = useCategoriesQuery()
  const { data: modelsData } = useModelsQuery()

  const sysStatus = deriveSystemStatus(healthData, {
    isLoading: isHealthLoading,
    isError: isHealthError,
  })
  const maxUploadBytes = healthData?.max_upload_bytes ?? DEFAULT_MAX_UPLOAD_BYTES
  const categories = useMemo(
    () => (categoriesData ? Object.keys(categoriesData.categories).sort() : []),
    [categoriesData],
  )
  const availableYoloModels = useMemo(
    () => modelsData?.yolo_models.filter((m) => m.available_for_demo || m.clean_research_eligible) ?? [],
    [modelsData],
  )

  useEffect(() => {
    if (categories.length > 0 && !category) {
      setCategory(categories[0])
    } else if (categories.length === 0 && category) {
      setCategory('')
    }
  }, [categories, category])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const mutation = useMutation({
    mutationFn: async (uploadFile: File) => {
      const formData = new FormData()
      formData.append('file', uploadFile)
      const params = new URLSearchParams({
        category,
        patchcore_protocol: patchcoreProtocol,
      })
      if (yoloModelId) {
        params.set('yolo_model_id', yoloModelId)
      }

      const { data } = await apiClient.post(`/inspect?${params.toString()}`, formData)
      return inspectResponseSchema.parse(data)
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['inspection-history'] })
      queryClient.invalidateQueries({ queryKey: ['reports-history'] })
      queryClient.invalidateQueries({ queryKey: ['system', 'analytics'] })
      queryClient.invalidateQueries({ queryKey: ['system', 'health'] })
    },
  })

  const clearSelectedFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(null)
    setPreviewUrl(null)
    setImageDims(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const handleFileSelection = async (selectedFile: File) => {
    mutation.reset()
    setUploadError(null)
    const check = await validateUploadFile(selectedFile, maxUploadBytes)
    if (!check.valid) {
      clearSelectedFile()
      setUploadError(check.reason)
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setImageDims(null)
    setFile(selectedFile)
    setPreviewUrl(URL.createObjectURL(selectedFile))
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      void handleFileSelection(e.target.files[0])
    }
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      void handleFileSelection(e.dataTransfer.files[0])
    }
  }

  const canRunModels =
    sysStatus.pipelineReady &&
    Boolean(file) &&
    Boolean(previewUrl) &&
    !uploadError &&
    Boolean(category) &&
    (patchcoreProtocol !== 'NONE' || Boolean(yoloModelId)) &&
    !mutation.isPending

  const selectedCategoryInfo = category ? categoriesData?.categories[category] : undefined
  const isToothbrushA2 =
    category === 'toothbrush' &&
    patchcoreProtocol === PROTOCOL_A2 &&
    selectedCategoryInfo?.calibration_status === 'NOT_CALIBRATABLE_AT_TARGET_ALPHA'

  return (
    <div className="space-y-6 max-w-6xl pb-8">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Manual Inspection</h1>
          <p className="mt-1 text-sm text-ink-secondary">
            Upload a PNG or JPEG image to inspect with frozen PatchCore and optional explicit YOLO11s seed models.
          </p>
        </div>
        <Badge variant={sysStatus.apiBadgeVariant} className="w-fit">
          {sysStatus.apiBadgeLabel}
        </Badge>
      </div>

      {healthData?.benchmark_demo_mode && (
        <div className="flex items-start gap-2.5 rounded-[var(--radius-md)] border border-line-border bg-surface-card p-3 text-xs text-ink-secondary">
          <Info className="h-4 w-4 shrink-0 mt-0.5 text-ink-primary" />
          <span>{healthData.benchmark_disclosure}</span>
        </div>
      )}

      {!sysStatus.pipelineReady && !isHealthLoading && (
        <div
          role="alert"
          className="rounded-[var(--radius-md)] border border-status-warning/30 bg-status-warning/10 p-3.5 text-sm text-status-warning"
        >
          <p className="font-medium">Inspection Disabled — {sysStatus.apiBadgeLabel}</p>
          <p className="text-xs mt-0.5">{sysStatus.statusExplanation}</p>
        </div>
      )}

      <div className="grid gap-6 md:grid-cols-2">
        <div className="space-y-6 min-w-0">
          <Card>
            <CardHeader>
              <CardTitle>Image Upload</CardTitle>
              <CardDescription>
                Drag & drop or click to upload PNG or JPEG (max {(maxUploadBytes / (1024 * 1024)).toFixed(0)} MiB)
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div
                className={`border-2 border-dashed rounded-lg p-6 flex flex-col items-center justify-center text-center cursor-pointer transition-colors ${
                  isDragging ? 'border-accent-industrial bg-surface-subtle/50' : 'border-line-border hover:bg-surface-subtle/40'
                }`}
                onDragOver={(e) => {
                  e.preventDefault()
                  setIsDragging(true)
                }}
                onDragLeave={(e) => {
                  e.preventDefault()
                  setIsDragging(false)
                }}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <input
                  type="file"
                  ref={fileInputRef}
                  className="hidden"
                  accept=".png,.jpg,.jpeg,image/png,image/jpeg"
                  onChange={handleFileChange}
                />

                {previewUrl ? (
                  <div className="relative w-full aspect-video flex items-center justify-center bg-black/5 rounded-md overflow-hidden">
                    <img
                      src={previewUrl}
                      alt="Uploaded image preview"
                      className="max-h-full max-w-full object-contain"
                      onLoad={(e) => {
                        const img = e.currentTarget
                        if (img.naturalWidth <= 0 || img.naturalHeight <= 0) {
                          clearSelectedFile()
                          setUploadError('Image decoded with zero dimensions.')
                        } else {
                          setImageDims({ w: img.naturalWidth, h: img.naturalHeight })
                        }
                      }}
                      onError={() => {
                        clearSelectedFile()
                        setUploadError('Browser could not decode this image file. Upload a valid PNG or JPEG.')
                      }}
                    />
                  </div>
                ) : (
                  <div className="py-10 flex flex-col items-center">
                    <UploadCloud className="h-10 w-10 text-ink-secondary mb-3" />
                    <p className="text-sm font-medium">Drop your PNG or JPEG image here</p>
                    <p className="text-xs text-ink-secondary mt-1">Signature and size validated before submission</p>
                  </div>
                )}
              </div>

              {uploadError && (
                <div
                  role="alert"
                  className="mt-3 rounded-[var(--radius-sm)] border border-status-fail/30 bg-status-fail/10 px-3 py-2 text-xs text-status-fail"
                >
                  {uploadError}
                </div>
              )}

              {file && previewUrl && (
                <div className="mt-4 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <ImageIcon className="h-4 w-4 shrink-0 text-ink-secondary" />
                    <span className="text-sm truncate text-ink-secondary">
                      {file.name} ({(file.size / 1024).toFixed(1)} KB)
                    </span>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      clearSelectedFile()
                      setUploadError(null)
                      mutation.reset()
                    }}
                  >
                    Clear
                  </Button>
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Inspection Configuration</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label htmlFor="inspect-category-select" className="text-sm font-medium block">
                  Product Category
                </label>
                <select
                  id="inspect-category-select"
                  className="flex h-10 w-full rounded-md border border-line-border bg-surface-base px-3 py-2 text-sm text-ink-primary focus:outline-none focus:ring-2 focus:ring-accent-industrial disabled:cursor-not-allowed disabled:opacity-50"
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                  disabled={isLoadingCategories || isCategoriesError || categories.length === 0 || mutation.isPending}
                >
                  {isLoadingCategories ? (
                    <option value="">Loading categories...</option>
                  ) : isCategoriesError ? (
                    <option value="">Failed to load categories</option>
                  ) : categories.length === 0 ? (
                    <option value="">No configured categories</option>
                  ) : (
                    categories.map((cat) => {
                      const cInfo = categoriesData?.categories[cat]
                      const note =
                        cInfo?.calibration_status === 'NOT_CALIBRATABLE_AT_TARGET_ALPHA'
                          ? ' (A2 Score Only)'
                          : ''
                      return (
                        <option key={cat} value={cat}>
                          {formatCategoryName(cat)}
                          {note}
                        </option>
                      )
                    })
                  )}
                </select>
              </div>

              <div className="space-y-2">
                <label htmlFor="inspect-patchcore-protocol" className="text-sm font-medium block">
                  PatchCore Protocol
                </label>
                <select
                  id="inspect-patchcore-protocol"
                  className="flex h-10 w-full rounded-md border border-line-border bg-surface-base px-3 py-2 text-sm text-ink-primary focus:outline-none focus:ring-2 focus:ring-accent-industrial disabled:cursor-not-allowed disabled:opacity-50"
                  value={patchcoreProtocol}
                  onChange={(e) => setPatchcoreProtocol(e.target.value)}
                  disabled={mutation.isPending}
                >
                  <option value={PROTOCOL_A2}>Protocol A2 — Normal-Only Calibrated (Registered Threshold)</option>
                  <option value={PROTOCOL_A1}>Protocol A1 — Threshold-Free Anomaly Score</option>
                  <option value="NONE">Skip PatchCore (YOLO Only)</option>
                </select>
              </div>

              {isToothbrushA2 && (
                <div
                  role="status"
                  className="rounded-[var(--radius-sm)] border border-status-warning/30 bg-status-warning/10 px-3 py-2 text-xs text-status-warning"
                >
                  <strong>Toothbrush A2 Note:</strong> <code>NOT_CALIBRATABLE_AT_TARGET_ALPHA</code> at α=0.05. Runs threshold-free scoring without inventing a binary PASS/FAIL threshold.
                </div>
              )}

              <div className="space-y-2">
                <label htmlFor="inspect-yolo-select" className="text-sm font-medium block">
                  YOLO11s Detector (Explicit Seed Selection)
                </label>
                <select
                  id="inspect-yolo-select"
                  className="flex h-10 w-full rounded-md border border-line-border bg-surface-base px-3 py-2 text-sm text-ink-primary focus:outline-none focus:ring-2 focus:ring-accent-industrial disabled:cursor-not-allowed disabled:opacity-50"
                  value={yoloModelId}
                  onChange={(e) => setYoloModelId(e.target.value)}
                  disabled={mutation.isPending}
                >
                  <option value="">None (PatchCore Only)</option>
                  {availableYoloModels.map((ym) => (
                    <option key={ym.model_id} value={ym.model_id}>
                      YOLO11s Protocol B — Seed {ym.training_seed ?? '?'} ({ym.model_id})
                    </option>
                  ))}
                </select>
                <p className="text-xs text-ink-secondary">
                  Models load lazily (1 resident model max) to respect 4 GB GPU VRAM.
                </p>
              </div>

              <Button
                className="w-full"
                disabled={!canRunModels}
                onClick={() => {
                  if (file && canRunModels) mutation.mutate(file)
                }}
              >
                {mutation.isPending ? (
                  <>
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    Running Inspection...
                  </>
                ) : (
                  'Run Inspection'
                )}
              </Button>
            </CardContent>
          </Card>
        </div>

        <div className="min-w-0">
          <Card className="h-full min-h-[420px]">
            <CardHeader>
              <CardTitle>Inspection Results</CardTitle>
            </CardHeader>
            <CardContent>
              {!mutation.isIdle && !mutation.isPending && !mutation.isError && mutation.data && previewUrl && (
                <div className="space-y-6 animate-fade-in-up">
                  <div
                    className={`p-4 rounded-lg flex items-center gap-3 ${
                      mutation.data.status === 'PASS'
                        ? 'bg-status-pass/10 text-status-pass border border-status-pass/20'
                        : mutation.data.status === 'UNTHRESHOLDED'
                          ? 'bg-status-warning/10 text-status-warning border border-status-warning/20'
                          : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                    }`}
                  >
                    {mutation.data.status === 'PASS' ? (
                      <CheckCircle className="h-7 w-7 shrink-0" />
                    ) : mutation.data.status === 'UNTHRESHOLDED' ? (
                      <AlertTriangle className="h-7 w-7 shrink-0" />
                    ) : (
                      <XCircle className="h-7 w-7 shrink-0" />
                    )}
                    <div>
                      <h3 className="font-semibold text-xl leading-none">{mutation.data.status}</h3>
                      <p className="text-xs mt-1.5 opacity-90">
                        {mutation.data.decision_note ||
                          (mutation.data.status === 'PASS'
                            ? 'Raw anomaly score did not exceed registered threshold and no YOLO defects were detected.'
                            : 'Anomaly threshold exceeded or YOLO defect detected.')}
                      </p>
                    </div>
                  </div>

                  {/* Calibration & Score Metrics */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 border border-line-border rounded-lg p-4 bg-surface-base text-sm">
                    <div>
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">Raw Score</p>
                      <p className="font-medium mt-1">
                        {mutation.data.raw_anomaly_score != null ? mutation.data.raw_anomaly_score.toFixed(4) : 'N/A'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">A2 Threshold</p>
                      <p className="font-medium mt-1">
                        {mutation.data.threshold != null ? mutation.data.threshold.toFixed(4) : 'None'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">Confidence</p>
                      <p className="font-medium mt-1">
                        {mutation.data.confidence != null ? `${(mutation.data.confidence * 100).toFixed(1)}%` : 'N/A'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">Proc. Time</p>
                      <p className="font-medium mt-1">
                        {mutation.data.processing_time_s != null ? `${(mutation.data.processing_time_s * 1000).toFixed(0)} ms` : 'N/A'}
                      </p>
                    </div>
                    <div className="col-span-2">
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">Calibration Status</p>
                      <p className="font-mono text-xs mt-1 break-all">
                        {mutation.data.calibration_status || 'N/A'}
                      </p>
                    </div>
                    <div className="col-span-2">
                      <p className="text-[11px] font-semibold text-ink-secondary uppercase">Detected Defects</p>
                      <div className="mt-1">
                        <DefectBadges defects={mutation.data.defect_type} />
                      </div>
                    </div>
                  </div>

                  {/* Provenance */}
                  <div className="rounded-md border border-line-border bg-surface-base p-3 text-xs space-y-1 text-ink-secondary">
                    <div>
                      <strong className="text-ink-primary">Runtime / Device:</strong> {mutation.data.runtime_mode} •{' '}
                      {mutation.data.device || 'unknown'}
                    </div>
                    {mutation.data.patchcore_model_id && (
                      <div className="truncate" title={mutation.data.patchcore_model_id}>
                        <strong className="text-ink-primary">PatchCore:</strong> {mutation.data.patchcore_model_id} (
                        {mutation.data.patchcore_protocol})
                      </div>
                    )}
                    {mutation.data.yolo_provenance && (
                      <div className="truncate" title={mutation.data.yolo_provenance.model_id || ''}>
                        <strong className="text-ink-primary">YOLO:</strong> {mutation.data.yolo_provenance.model_id} • Seed{' '}
                        {mutation.data.yolo_provenance.training_seed ?? '?'} • Status{' '}
                        {mutation.data.yolo_provenance.inference_status || 'COMPLETED'}
                      </div>
                    )}
                  </div>

                  {/* YOLO Bounding Boxes (only if YOLO ran) */}
                  {mutation.data.yolo_provenance && (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold">
                          YOLO11s Detections ({mutation.data.yolo_detections?.length ?? 0})
                        </h3>
                        <Badge variant="default">Seed {mutation.data.yolo_provenance.training_seed ?? '?'}</Badge>
                      </div>
                      <BoundingBoxOverlay
                        imageSrc={previewUrl}
                        naturalWidth={imageDims?.w ?? 640}
                        naturalHeight={imageDims?.h ?? 640}
                        detections={mutation.data.yolo_detections ?? []}
                      />
                      {mutation.data.yolo_detections && mutation.data.yolo_detections.length > 0 ? (
                        <div className="overflow-x-auto border border-line-border rounded-md">
                          <table className="w-full text-xs text-left">
                            <thead className="bg-surface-subtle text-ink-secondary uppercase">
                              <tr>
                                <th className="px-3 py-2">Class</th>
                                <th className="px-3 py-2">Confidence</th>
                                <th className="px-3 py-2">BBox (x1, y1, x2, y2)</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-line-border">
                              {mutation.data.yolo_detections.map((det, idx) => (
                                <tr key={idx}>
                                  <td className="px-3 py-2 font-mono">{det.class}</td>
                                  <td className="px-3 py-2">{(det.confidence * 100).toFixed(1)}%</td>
                                  <td className="px-3 py-2 font-mono">[{det.bbox.join(', ')}]</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <p className="text-xs text-ink-secondary">
                          YOLO inference completed with 0 bounding-box detections above threshold.
                        </p>
                      )}
                    </div>
                  )}

                  {/* Image-Level PatchCore Anomaly Map */}
                  {mutation.data.heatmap_base64 && (
                    <div className="space-y-2">
                      <div>
                        <h3 className="text-sm font-semibold">PatchCore Anomaly Heatmap</h3>
                        <p className="text-xs text-ink-secondary">
                          Image-level PatchCore anomaly score map (not pixel-level supervised defect segmentation).
                        </p>
                      </div>
                      <HeatmapViewer
                        originalImageSrc={previewUrl}
                        heatmapBase64={mutation.data.heatmap_base64}
                      />
                    </div>
                  )}
                </div>
              )}

              {mutation.isPending && <InferenceProgress />}

              {mutation.isIdle && (
                <EmptyState
                  className="h-full border-none bg-transparent"
                  icon={AlertTriangle}
                  title="Awaiting Image"
                  description="Upload a PNG or JPEG image and select model options to run inspection."
                />
              )}

              {mutation.isError && (
                <ErrorState
                  className="h-full"
                  title="Inspection Failed"
                  error={mutation.error as Error}
                />
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
