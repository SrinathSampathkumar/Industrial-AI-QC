import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import {
  categoriesResponseSchema,
  healthResponseSchema,
} from '@/lib/schemas/api'

export function useHealthQuery() {
  return useQuery({
    queryKey: ['system', 'health'],
    queryFn: async () => {
      const { data } = await apiClient.get('/health')
      return healthResponseSchema.parse(data)
    },
    staleTime: 30_000,
    retry: 2,
  })
}

export function useCategoriesQuery() {
  return useQuery({
    queryKey: ['system', 'categories'],
    queryFn: async () => {
      const { data } = await apiClient.get('/categories')
      return categoriesResponseSchema.parse(data)
    },
    staleTime: 5 * 60_000,
    retry: 2,
  })
}
