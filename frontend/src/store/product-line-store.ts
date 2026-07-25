import { create } from 'zustand'
import { persist } from 'zustand/middleware'

type ProductLineState = {
  activeLine: string | null
  setActiveLine: (line: string | null) => void
}

export const useProductLineStore = create<ProductLineState>()(
  persist(
    (set) => ({
      activeLine: null,
      setActiveLine: (line) => set({ activeLine: line }),
    }),
    { name: 'industrial-ai-qc-active-line' },
  ),
)
