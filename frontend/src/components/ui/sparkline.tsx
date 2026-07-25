interface SparklineProps {
  data: number[]
  width?: number | string
  height?: number
  color?: string
  strokeWidth?: number
}

export function Sparkline({
  data,
  width = '100%',
  height = 40,
  color = 'currentColor',
  strokeWidth = 2,
}: SparklineProps) {
  if (!data || data.length === 0) return null

  const min = Math.min(...data)
  const max = Math.max(...data)
  const range = max - min || 1 // avoid division by zero

  // Normalize points between 0 and 1
  const points = data.map((val, i) => {
    const x = i / (data.length - 1)
    const y = 1 - (val - min) / range // 1 is bottom, 0 is top
    return { x, y }
  })

  const pathD = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x * 100} ${p.y * 100}`)
    .join(' ')

  return (
    <svg
      width={width}
      height={height}
      viewBox="0 -5 100 110"
      preserveAspectRatio="none"
      className="overflow-visible"
    >
      <path
        d={pathD}
        fill="none"
        stroke={color}
        strokeWidth={strokeWidth}
        vectorEffect="non-scaling-stroke"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}
