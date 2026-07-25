import { useEffect } from 'react'
import { useCategoriesQuery } from '@/hooks/use-system'
import { useProductLineStore } from '@/store/product-line-store'
import { cn } from '@/lib/utils'

export function ProductLineSwitcher() {
  const { data, isLoading } = useCategoriesQuery()
  const activeLine = useProductLineStore((s) => s.activeLine)
  const setActiveLine = useProductLineStore((s) => s.setActiveLine)

  const categories = data
    ? Object.keys(data.categories).sort()
    : []

  useEffect(() => {
    if (!activeLine && categories.length > 0) {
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
        onChange={(event) =>
          setActiveLine(event.target.value || null)
        }
        disabled={isLoading || categories.length === 0}
        aria-label="Select active product line"
      >
        {categories.length === 0 ? (
          <option value="">No categories</option>
        ) : (
          categories.map((category) => (
            <option key={category} value={category}>
              {category.replace(/_/g, ' ')}
            </option>
          ))
        )}
      </select>
    </label>
  )
}
