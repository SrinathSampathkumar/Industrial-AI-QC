import type { YoloDetection } from '@/lib/schemas/api'

interface BoundingBoxOverlayProps {
  imageSrc: string
  naturalWidth: number
  naturalHeight: number
  detections: YoloDetection[]
}

export function BoundingBoxOverlay({
  imageSrc,
  naturalWidth,
  naturalHeight,
  detections,
}: BoundingBoxOverlayProps) {
  const safeW = naturalWidth > 0 ? naturalWidth : 640
  const safeH = naturalHeight > 0 ? naturalHeight : 640

  return (
    <div className="relative w-full aspect-video bg-black/10 rounded-lg overflow-hidden border border-line-border flex items-center justify-center">
      <div className="relative max-w-full max-h-full flex items-center justify-center">
        <img
          src={imageSrc}
          alt="Inspected image with YOLO bounding boxes"
          className="max-h-[340px] max-w-full object-contain block"
        />
        {detections.length > 0 && (
          <svg
            viewBox={`0 0 ${safeW} ${safeH}`}
            preserveAspectRatio="xMidYMid meet"
            className="pointer-events-none absolute inset-0 w-full h-full"
            aria-label="YOLO detection bounding boxes"
          >
            {detections.map((det, idx) => {
              const [x1 = 0, y1 = 0, x2 = 0, y2 = 0] = det.bbox
              const w = Math.max(0, x2 - x1)
              const h = Math.max(0, y2 - y1)
              const label = `${det.defect || det.class} ${(det.confidence * 100).toFixed(1)}%`
              const labelY = y1 > 18 ? y1 - 4 : y1 + 14
              return (
                <g key={`${det.class}-${idx}`}>
                  <rect
                    x={x1}
                    y={y1}
                    width={w}
                    height={h}
                    fill="rgba(239, 68, 68, 0.14)"
                    stroke="#ef4444"
                    strokeWidth={Math.max(2, safeW * 0.004)}
                  />
                  <text
                    x={x1 + 2}
                    y={labelY}
                    fill="#fef2f2"
                    stroke="#7f1d1d"
                    strokeWidth={Math.max(0.5, safeW * 0.0015)}
                    fontSize={Math.max(12, safeW * 0.025)}
                    fontWeight="600"
                  >
                    {label}
                  </text>
                </g>
              )
            })}
          </svg>
        )}
      </div>
    </div>
  )
}
