import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatRoleLabel(role: string): string {
  return role
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

export function formatDefectName(name: string | null | undefined): string {
  if (!name) return '-'
  return name
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

export function formatCategoryName(name: string | null | undefined): string {
  if (!name) return '-'
  return name
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

export function parseDefects(defectType: string | string[] | null | undefined): string[] {
  if (!defectType) return []
  if (Array.isArray(defectType)) return defectType
  return defectType.split(',').map(s => s.trim()).filter(Boolean)
}
