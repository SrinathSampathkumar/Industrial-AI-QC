import axios, { type AxiosError, type InternalAxiosRequestConfig } from 'axios'
import {
  apiErrorSchema,
  type NormalizedApiError,
} from '@/lib/schemas/api'
import { useSessionStore } from '@/store/session-store'

const baseURL =
  import.meta.env.VITE_API_BASE_URL?.trim() || '/api'

export const apiClient = axios.create({
  baseURL,
  timeout: 120_000,
})

let onUnauthorized: (() => void) | null = null

export function registerUnauthorizedHandler(handler: () => void) {
  onUnauthorized = handler
}

apiClient.interceptors.request.use((config: InternalAxiosRequestConfig) => {
  const token = useSessionStore.getState().token
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

export function normalizeApiError(error: unknown): NormalizedApiError {
  if (!axios.isAxiosError(error)) {
    return {
      kind: 'unknown',
      message: 'Something went wrong. Try again.',
    }
  }

  const axiosError = error as AxiosError
  if (!axiosError.response) {
    return {
      kind: 'network',
      message:
        "Couldn't reach the inspection service. Retry, or check your connection.",
    }
  }

  const status = axiosError.response.status
  const parsed = apiErrorSchema.safeParse(axiosError.response.data)
  const detail = parsed.success ? parsed.data.detail : undefined
  const messageFromBody =
    (parsed.success && parsed.data.message) ||
    (typeof detail === 'string' ? detail : undefined) ||
    axiosError.message

  if (status === 401) {
    return {
      kind: 'unauthorized',
      message: 'Your session expired. Sign in again.',
      status,
    }
  }

  if (status === 422 || status === 400 || status === 415 || status === 413) {
    return {
      kind: 'validation',
      message: messageFromBody,
      status,
    }
  }

  if (status >= 500) {
    return {
      kind: 'server',
      message:
        "The inspection service returned an error. Retry in a moment or contact support.",
      status,
    }
  }

  return {
    kind: 'unknown',
    message: messageFromBody,
    status,
  }
}

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    const normalized = normalizeApiError(error)
    if (normalized.kind === 'unauthorized') {
      useSessionStore.getState().clearSession()
      onUnauthorized?.()
    }
    return Promise.reject(normalized)
  },
)
