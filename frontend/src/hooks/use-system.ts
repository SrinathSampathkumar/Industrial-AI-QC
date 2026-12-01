import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import {
  categoriesResponseSchema,
  healthResponseSchema,
  modelsResponseSchema,
} from '@/lib/schemas/api'

export function useHealthQuery() {
  return useQuery({
    queryKey: ['system', 'health'],
    queryFn: async () => {
      const { data } = await apiClient.get('/health')
      return healthResponseSchema.parse(data)
    },
    staleTime: 15_000,
    retry: 1,
  })
}

export function useCategoriesQuery() {
  return useQuery({
    queryKey: ['system', 'categories'],
    queryFn: async () => {
      const { data } = await apiClient.get('/categories')
      const parsed = categoriesResponseSchema.parse(data)
      const availableCategories = Object.fromEntries(
        Object.entries(parsed.categories).filter(([, info]) => info.available && info.trained),
      )

      return {
        ...parsed,
        total: Object.keys(availableCategories).length,
        allTotal: parsed.total,
        allCategories: parsed.categories,
        categories: availableCategories,
      }
    },
    staleTime: 60_000,
    retry: 1,
  })
}

export function useModelsQuery() {
  return useQuery({
    queryKey: ['system', 'models'],
    queryFn: async () => {
      const { data } = await apiClient.get('/models')
      return modelsResponseSchema.parse(data)
    },
    staleTime: 60_000,
    retry: 1,
  })
}
