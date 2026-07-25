
import { Badge } from '@/components/ui/badge'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { formatDefectName, parseDefects } from '@/lib/utils'

interface DefectBadgesProps {
  defects: string | string[] | null | undefined
}

export function DefectBadges({ defects }: DefectBadgesProps) {
  const parsedDefects = parseDefects(defects)

  if (parsedDefects.length === 0) {
    return <span className="text-ink-secondary">-</span>
  }

  const MAX_BADGES = 4
  const visibleDefects = parsedDefects.slice(0, MAX_BADGES)
  const hiddenCount = parsedDefects.length - MAX_BADGES

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {visibleDefects.map((defect, i) => (
        <TooltipProvider key={i} delayDuration={300}>
          <Tooltip>
            <TooltipTrigger asChild>
              <Badge variant="default" className="max-w-[120px] truncate cursor-default text-xs font-normal hover:bg-surface-subtle transition-colors">
                {formatDefectName(defect)}
              </Badge>
            </TooltipTrigger>
            <TooltipContent>
              {formatDefectName(defect)}
            </TooltipContent>
          </Tooltip>
        </TooltipProvider>
      ))}
      {hiddenCount > 0 && (
        <Badge variant="default" className="text-xs font-normal">
          +{hiddenCount} more
        </Badge>
      )}
    </div>
  )
}
