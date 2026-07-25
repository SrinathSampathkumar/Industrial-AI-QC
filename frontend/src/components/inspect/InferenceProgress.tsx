import { useState, useEffect } from 'react'
import { CheckCircle2, Loader2, Circle } from 'lucide-react'

const STAGES = [
  'Uploading image',
  'Detecting product',
  'Running anomaly detection',
  'Generating heatmap',
  'Preparing report'
]

export function InferenceProgress() {
  const [activeStage, setActiveStage] = useState(0)

  useEffect(() => {
    // Simulate progression through stages while the actual backend request is pending
    const interval = setInterval(() => {
      setActiveStage((prev) => {
        if (prev < STAGES.length - 1) {
          return prev + 1
        }
        return prev
      })
    }, 800) // advance every 800ms

    return () => clearInterval(interval)
  }, [])

  return (
    <div className="flex flex-col items-start justify-center h-full max-w-sm mx-auto space-y-4 p-8">
      <div className="mb-4">
        <h3 className="text-lg font-medium tracking-tight animate-pulse-slow">Analyzing Inspection...</h3>
        <p className="text-sm text-ink-secondary">Please wait while the AI pipeline processes the image.</p>
      </div>
      
      <div className="space-y-4 w-full">
        {STAGES.map((stage, index) => {
          const isCompleted = index < activeStage
          const isActive = index === activeStage
          const isPending = index > activeStage

          return (
            <div 
              key={stage} 
              className={`flex items-center gap-3 transition-opacity duration-300 ${isPending ? 'opacity-30' : 'opacity-100'}`}
            >
              {isCompleted ? (
                <CheckCircle2 className="h-5 w-5 text-status-pass" />
              ) : isActive ? (
                <Loader2 className="h-5 w-5 text-accent-industrial animate-spin" />
              ) : (
                <Circle className="h-5 w-5 text-ink-secondary" />
              )}
              <span className={`text-sm ${isActive ? 'font-medium text-ink-primary' : 'text-ink-secondary'}`}>
                {stage}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}
