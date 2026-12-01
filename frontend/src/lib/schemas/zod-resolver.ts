import type { FieldError, FieldErrors, FieldValues, Resolver } from 'react-hook-form'
import type { z } from 'zod'

/**
 * React Hook Form resolver compatible with Zod v4 `safeParseAsync`,
 * avoiding the uncaught ZodError thrown by @hookform/resolvers v3.
 */
export function zodV4Resolver<TFieldValues extends FieldValues>(
  schema: z.ZodType<TFieldValues>,
): Resolver<TFieldValues> {
  return async (values) => {
    const result = await schema.safeParseAsync(values)
    if (result.success) {
      return {
        values: result.data,
        errors: {},
      }
    }

    const fieldErrors: Record<string, FieldError> = {}
    for (const issue of result.error.issues) {
      const path = issue.path.length > 0 ? issue.path.join('.') : 'root'
      if (!fieldErrors[path]) {
        fieldErrors[path] = {
          type: issue.code,
          message: issue.message,
        }
      }
    }

    return {
      values: {},
      errors: fieldErrors as FieldErrors<TFieldValues>,
    }
  }
}
