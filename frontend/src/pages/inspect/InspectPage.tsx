import React, { useState, useRef } from 'react'
import { useMutation } from '@tanstack/react-query'
import { UploadCloud, CheckCircle, XCircle, AlertTriangle, Image as ImageIcon, Loader2 } from 'lucide-react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { apiClient } from '@/lib/api-client'
import { inspectResponseSchema } from '@/lib/schemas/api'
import { useCategoriesQuery } from '@/hooks/use-system'
import { ErrorState } from '@/components/ui/error-state'
import { EmptyState } from '@/components/ui/empty-state'
import { InferenceProgress } from '@/components/inspect/InferenceProgress'
import { HeatmapViewer } from '@/components/inspect/HeatmapViewer'
import { DefectBadges } from '@/components/ui/defect-badges'
import { formatCategoryName } from '@/lib/utils'

export function InspectPage() {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [category, setCategory] = useState<string>('')
  const [isDragging, setIsDragging] = useState(false)
  
  const fileInputRef = useRef<HTMLInputElement>(null)
  const { data: categoriesData, isLoading: isLoadingCategories } = useCategoriesQuery()

  const categories = categoriesData ? Object.keys(categoriesData.categories).sort() : []
  
  // Set default category once loaded
  React.useEffect(() => {
    if (categories.length > 0 && !category) {
      setCategory(categories[0])
    }
  }, [categories, category])

  const mutation = useMutation({
    mutationFn: async (uploadFile: File) => {
      const formData = new FormData()
      formData.append('file', uploadFile)
      
      const { data } = await apiClient.post(`/inspect?category=${category}`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })
      
      // Validation may fail if the API schema is slightly different than our zod schema, 
      // but let's parse it strictly to adhere to the requirements.
      return inspectResponseSchema.parse(data)
    },
  })

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0])
    }
  }

  const handleFileSelection = (selectedFile: File) => {
    setFile(selectedFile)
    setPreviewUrl(URL.createObjectURL(selectedFile))
    mutation.reset()
  }

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(true)
  }

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0])
    }
  }

  const handleInspect = () => {
    if (!file || !category) return
    mutation.mutate(file)
  }

  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Manual Inspection</h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Upload an image to run a one-off inspection through the hybrid PatchCore and YOLO pipeline.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Image Upload</CardTitle>
              <CardDescription>Drag & drop or click to upload</CardDescription>
            </CardHeader>
            <CardContent>
              <div 
                className={`border-2 border-dashed rounded-lg p-8 flex flex-col items-center justify-center text-center cursor-pointer transition-colors ${
                  isDragging ? 'border-brand-primary bg-brand-primary/5' : 'border-line-border hover:bg-surface-subtle'
                }`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <input 
                  type="file" 
                  ref={fileInputRef} 
                  className="hidden" 
                  accept="image/jpeg,image/png,image/bmp,image/webp,image/tiff" 
                  onChange={handleFileChange}
                />
                
                {previewUrl ? (
                  <div className="relative w-full aspect-video flex items-center justify-center bg-black/5 rounded-md overflow-hidden">
                    <img src={previewUrl} alt="Uploaded image preview" className="max-h-full max-w-full object-contain" />
                  </div>
                ) : (
                  <div className="py-12 flex flex-col items-center">
                    <UploadCloud className="h-10 w-10 text-ink-secondary mb-4" />
                    <p className="text-sm font-medium">Drop your image here</p>
                    <p className="text-xs text-ink-secondary mt-1">Supports JPG, PNG, BMP, WEBP</p>
                  </div>
                )}
              </div>

              {file && previewUrl && (
                <div className="mt-4 flex items-center justify-between">
                  <div className="flex items-center gap-2 overflow-hidden">
                    <ImageIcon className="h-4 w-4 shrink-0 text-ink-secondary" />
                    <span className="text-sm truncate text-ink-secondary">{file.name}</span>
                  </div>
                  <Button variant="secondary" size="sm" onClick={() => {
                    setFile(null)
                    setPreviewUrl(null)
                    mutation.reset()
                  }}>
                    Clear
                  </Button>
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Inspection Settings</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium">Product Category</label>
                <select 
                  className="flex h-10 w-full items-center justify-between rounded-md border border-line-border bg-surface-base px-3 py-2 text-sm placeholder:text-ink-secondary focus:outline-none focus:ring-2 focus:ring-brand-primary focus:border-brand-primary disabled:cursor-not-allowed disabled:opacity-50"
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                  disabled={isLoadingCategories || mutation.isPending}
                >
                  <option value="">Select Category</option>
                  {categories.map((cat) => (
                    <option key={cat} value={cat}>{formatCategoryName(cat)}</option>
                  ))}
                </select>
              </div>

              <Button 
                className="w-full" 
                disabled={!file || !category || mutation.isPending}
                onClick={handleInspect}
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

        <div>
          <Card className="h-full min-h-[400px]">
            <CardHeader>
              <CardTitle>Inspection Results</CardTitle>
            </CardHeader>
            <CardContent>
              {!mutation.isIdle && !mutation.isPending && !mutation.isError && mutation.data && previewUrl && (
                <div className="space-y-8 animate-fade-in-up">
                  {/* Status Banner */}
                  <div className={`p-5 rounded-lg flex items-center gap-4 ${
                    mutation.data.status === 'PASS' 
                      ? 'bg-status-pass/10 text-status-pass border border-status-pass/20' 
                      : 'bg-status-fail/10 text-status-fail border border-status-fail/20'
                  }`}>
                    {mutation.data.status === 'PASS' ? (
                      <CheckCircle className="h-8 w-8" />
                    ) : (
                      <XCircle className="h-8 w-8" />
                    )}
                    <div>
                      <h3 className="font-semibold text-xl leading-none">{mutation.data.status}</h3>
                      <p className="text-sm mt-1.5 opacity-90 font-medium">
                        {mutation.data.status === 'PASS' 
                          ? 'No anomalies detected.' 
                          : 'Product failed inspection.'}
                      </p>
                    </div>
                  </div>

                  {/* Details Grid */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 border border-line-border rounded-lg p-4 bg-surface-base">
                    <div className="space-y-1.5 opacity-0 animate-[fade-in-up_0.5s_ease-out_0.1s_forwards]">
                      <p className="text-xs font-semibold text-ink-secondary uppercase tracking-wider">Detected Defects</p>
                      <div className="pt-1">
                        <DefectBadges defects={mutation.data.defect_type} />
                      </div>
                    </div>
                    <div className="space-y-1.5 opacity-0 animate-[fade-in-up_0.5s_ease-out_0.2s_forwards]">
                      <p className="text-xs font-semibold text-ink-secondary uppercase tracking-wider">Confidence</p>
                      <p className="font-medium text-ink-primary">
                        {mutation.data.confidence ? `${(mutation.data.confidence * 100).toFixed(1)}%` : 'N/A'}
                      </p>
                    </div>
                    <div className="space-y-1.5 opacity-0 animate-[fade-in-up_0.5s_ease-out_0.3s_forwards]">
                      <p className="text-xs font-semibold text-ink-secondary uppercase tracking-wider">Anomaly Score</p>
                      <p className="font-medium text-ink-primary">
                        {mutation.data.anomaly_score !== undefined ? mutation.data.anomaly_score.toFixed(2) : 'N/A'}
                      </p>
                    </div>
                    <div className="space-y-1.5 opacity-0 animate-[fade-in-up_0.5s_ease-out_0.4s_forwards]">
                      <p className="text-xs font-semibold text-ink-secondary uppercase tracking-wider">Proc. Time</p>
                      <p className="font-medium text-ink-primary">
                        {mutation.data.processing_time_s ? `${(mutation.data.processing_time_s * 1000).toFixed(0)} ms` : 'N/A'}
                      </p>
                    </div>
                  </div>

                  {/* Heatmap Viewer */}
                  {mutation.data.heatmap_base64 && (
                    <div className="opacity-0 animate-[fade-in-up_0.5s_ease-out_0.5s_forwards]">
                      <h3 className="text-sm font-semibold mb-3">Analysis Visualization</h3>
                      <HeatmapViewer 
                        originalImageSrc={previewUrl} 
                        heatmapBase64={mutation.data.heatmap_base64} 
                      />
                    </div>
                  )}
                </div>
              )}

              {mutation.isPending && (
                <InferenceProgress />
              )}

              {mutation.isIdle && (
                <EmptyState 
                  className="h-full border-none bg-transparent"
                  icon={AlertTriangle}
                  title="Awaiting Image"
                  description="Upload an image to see results"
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
