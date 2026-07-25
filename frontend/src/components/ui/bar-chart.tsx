import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'

interface BarChartProps {
  data: { label: string; value: number }[]
  height?: number
}

export function BarChart({ data, height = 120 }: BarChartProps) {
  if (!data || data.length === 0) return null

  const max = Math.max(...data.map((d) => d.value))

  return (
    <div className="flex items-end justify-between w-full gap-1 mt-4" style={{ height }}>
      <TooltipProvider delayDuration={0}>
        {data.map((item, i) => {
          const percentage = max > 0 ? (item.value / max) * 100 : 0
          return (
            <Tooltip key={i}>
              <TooltipTrigger asChild>
                <div className="relative flex-1 flex flex-col justify-end group">
                  <div 
                    className="w-full bg-accent-industrial rounded-t-sm transition-all duration-300 ease-out group-hover:opacity-80"
                    style={{ height: `${percentage}%`, minHeight: percentage > 0 ? '4px' : '0' }}
                  />
                  {/* Invisible hit area for tooltip to trigger more easily */}
                  <div className="absolute inset-0 top-auto bottom-0 w-full h-full cursor-pointer" />
                </div>
              </TooltipTrigger>
              <TooltipContent className="bg-surface-card border-line-border text-ink-primary shadow-elevated">
                <p className="text-xs font-semibold">{item.label}</p>
                <p className="text-sm font-medium">{item.value.toLocaleString()}</p>
              </TooltipContent>
            </Tooltip>
          )
        })}
      </TooltipProvider>
    </div>
  )
}
