import * as React from 'react'
import { useState, useRef } from 'react'
import { ZoomIn, ZoomOut, Maximize, RefreshCcw } from 'lucide-react'
import { Button } from '@/components/ui/button'

interface HeatmapViewerProps {
  originalImageSrc: string
  heatmapBase64: string
}

export function HeatmapViewer({ originalImageSrc, heatmapBase64 }: HeatmapViewerProps) {
  const [activeTab, setActiveTab] = useState<'original' | 'overlay' | 'heatmap'>('overlay')
  const [opacity, setOpacity] = useState(0.5)
  const [scale, setScale] = useState(1)
  const [position, setPosition] = useState({ x: 0, y: 0 })
  const [isDragging, setIsDragging] = useState(false)
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 })
  const containerRef = useRef<HTMLDivElement>(null)

  const heatmapSrc = `data:image/png;base64,${heatmapBase64}`

  const handleZoomIn = () => setScale(prev => Math.min(prev + 0.25, 4))
  const handleZoomOut = () => setScale(prev => Math.max(prev - 0.25, 0.5))
  const handleReset = () => {
    setScale(1)
    setPosition({ x: 0, y: 0 })
  }

  const handleFullscreen = () => {
    if (containerRef.current) {
      if (document.fullscreenElement) {
        document.exitFullscreen()
      } else {
        containerRef.current.requestFullscreen()
      }
    }
  }

  const handleMouseDown = (e: React.MouseEvent) => {
    setIsDragging(true)
    setDragStart({ x: e.clientX - position.x, y: e.clientY - position.y })
  }

  const handleMouseMove = (e: React.MouseEvent) => {
    if (isDragging) {
      setPosition({
        x: e.clientX - dragStart.x,
        y: e.clientY - dragStart.y
      })
    }
  }

  const handleMouseUp = () => {
    setIsDragging(false)
  }

  return (
    <div className="flex flex-col space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex space-x-1 p-1 bg-surface-base rounded-md border border-line-border">
          {(['original', 'overlay', 'heatmap'] as const).map(tab => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-3 py-1.5 text-xs font-medium rounded capitalize transition-colors ${
                activeTab === tab 
                  ? 'bg-surface-card shadow-sm text-ink-primary' 
                  : 'text-ink-secondary hover:text-ink-primary'
              }`}
            >
              {tab}
            </button>
          ))}
        </div>

        {activeTab === 'overlay' && (
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-ink-secondary">Opacity</span>
            <input 
              type="range" 
              min="0" max="1" step="0.05" 
              value={opacity} 
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              className="w-24 accent-accent-industrial"
            />
          </div>
        )}
      </div>

      <div 
        ref={containerRef}
        className="relative w-full aspect-video bg-black/5 rounded-lg overflow-hidden border border-line-border"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <div 
          className="absolute inset-0 flex items-center justify-center cursor-grab active:cursor-grabbing"
          style={{ transform: `scale(${scale}) translate(${position.x / scale}px, ${position.y / scale}px)`, transformOrigin: 'center', transition: isDragging ? 'none' : 'transform 0.1s' }}
        >
          {activeTab !== 'heatmap' && (
            <img src={originalImageSrc} alt="Original" className="absolute max-h-full max-w-full object-contain pointer-events-none" />
          )}
          {activeTab !== 'original' && (
            <img 
              src={heatmapSrc} 
              alt="Heatmap" 
              className="absolute max-h-full max-w-full object-contain pointer-events-none mix-blend-multiply" 
              style={{ opacity: activeTab === 'overlay' ? opacity : 1 }}
            />
          )}
        </div>

        <div className="absolute bottom-4 right-4 flex items-center gap-1 bg-surface-card/90 backdrop-blur-sm p-1 rounded-md border border-line-border shadow-sm">
          <Button variant="ghost" size="icon" className="h-8 w-8 rounded-sm" onClick={handleZoomOut}><ZoomOut className="h-4 w-4" /></Button>
          <Button variant="ghost" size="icon" className="h-8 w-8 rounded-sm" onClick={handleReset}><RefreshCcw className="h-4 w-4" /></Button>
          <Button variant="ghost" size="icon" className="h-8 w-8 rounded-sm" onClick={handleZoomIn}><ZoomIn className="h-4 w-4" /></Button>
          <div className="w-px h-4 bg-line-border mx-1" />
          <Button variant="ghost" size="icon" className="h-8 w-8 rounded-sm" onClick={handleFullscreen}><Maximize className="h-4 w-4" /></Button>
        </div>
      </div>
    </div>
  )
}
