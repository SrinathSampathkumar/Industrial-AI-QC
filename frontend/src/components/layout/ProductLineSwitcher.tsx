import { useEffect, useMemo } from 'react'
import { useCategoriesQuery } from '@/hooks/use-system'
import { useProductLineStore } from '@/store/product-line-store'
import { cn, formatCategoryName } from '@/lib/utils'

export function ProductLineSwitcher() {
  const { data, isLoading, isError } = useCategoriesQuery()
  const activeLine = useProductLineStore((s) => s.activeLine)
  const setActiveLine = useProductLineStore((s) => s.setActiveLine)

  const categories = useMemo(
    () => (data ? Object.keys(data.categories).sort() : []),
    [data],
  )

  useEffect(() => {
    if (categories.length === 0 && activeLine) {
      setActiveLine(null)
    } else if (!activeLine && categories.length > 0) {
      setActiveLine(categories[0] ?? null)
    }
  }, [activeLine, categories, setActiveLine])

  return (
    <label className="hidden items-center gap-2 text-xs text-ink-secondary sm:flex">
      <span className="whitespace-nowrap">Product line</span>
      <select
        className={cn(
          'h-9 min-w-[9rem] rounded-[var(--radius-md)] border border-line-border bg-surface-card px-2 text-sm text-ink-primary',
          isLoading && 'opacity-60',
        )}
        value={activeLine ?? ''}
        onChange={(event) => setActiveLine(event.target.value || null)}
        disabled={isLoading || isError || categories.length === 0}
        aria-label="Select active product line"
      >
        {isLoading ? (
          <option value="">Loading...</option>
        ) : isError ? (
          <option value="">API unavailable</option>
        ) : categories.length === 0 ? (
          <option value="">No models configured</option>
        ) : (
          categories.map((category) => (
            <option key={category} value={category}>
              {formatCategoryName(category)}
            </option>
          ))
        )}
      </select>
    </label>
  )
}
