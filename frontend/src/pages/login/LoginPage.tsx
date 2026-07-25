import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { useNavigate, useLocation, Link } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { loginFormSchema, type LoginFormValues } from '@/lib/schemas/api'
import { useLoginMutation } from '@/hooks/use-auth'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'

export function LoginPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const loginMutation = useLoginMutation()

  const from =
    (location.state as { from?: string } | null)?.from ?? '/dashboard'

  const form = useForm<LoginFormValues>({
    resolver: zodResolver(loginFormSchema),
    defaultValues: {
      email: '',
      password: '',
      rememberDevice: false,
    },
  })

  const onSubmit = form.handleSubmit(async (values) => {
    try {
      await loginMutation.mutateAsync(values)
      navigate(from, { replace: true })
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Incorrect email or password'
      form.setError('root', { message })
    }
  })

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-surface-base p-4">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 opacity-[0.35] dark:opacity-20"
        style={{
          backgroundImage:
            'linear-gradient(var(--line-border) 1px, transparent 1px), linear-gradient(90deg, var(--line-border) 1px, transparent 1px)',
          backgroundSize: '32px 32px',
        }}
      />

      <Card className="relative z-10 w-full max-w-md shadow-[var(--shadow-elevated)]">
        <CardHeader>
          <CardTitle className="text-xl">Industrial AI QC</CardTitle>
          <CardDescription>
            Sign in to run inspections and review quality data for your plant.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form className="space-y-4" onSubmit={onSubmit} noValidate>
            {form.formState.errors.root && (
              <div
                role="alert"
                className="rounded-[var(--radius-md)] border border-status-fail/30 bg-status-fail/10 px-3 py-2 text-sm text-status-fail"
              >
                {form.formState.errors.root.message}
              </div>
            )}

            <div className="space-y-2">
              <Label htmlFor="email">Work email</Label>
              <Input
                id="email"
                type="email"
                autoComplete="username"
                {...form.register('email')}
              />
              {form.formState.errors.email && (
                <p className="text-xs text-status-fail">
                  {form.formState.errors.email.message}
                </p>
              )}
            </div>

            <div className="space-y-2">
              <Label htmlFor="password">Password</Label>
              <Input
                id="password"
                type="password"
                autoComplete="current-password"
                {...form.register('password')}
              />
              {form.formState.errors.password && (
                <p className="text-xs text-status-fail">
                  {form.formState.errors.password.message}
                </p>
              )}
            </div>

            <label className="flex items-center gap-2 text-sm text-ink-secondary">
              <input
                type="checkbox"
                className="h-4 w-4 rounded border-line-border"
                {...form.register('rememberDevice')}
              />
              Remember this device
            </label>

            <Button
              type="submit"
              className="w-full"
              disabled={loginMutation.isPending}
            >
              {loginMutation.isPending ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                  Signing in…
                </>
              ) : (
                'Sign in'
              )}
            </Button>

            <p className="text-center text-xs text-ink-secondary">
              <button
                type="button"
                className="text-accent-industrial hover:underline"
                onClick={() =>
                  form.setError('root', {
                    message:
                      'Password reset is not configured yet. Contact your plant administrator.',
                  })
                }
              >
                Forgot password?
              </button>
            </p>

            {import.meta.env.VITE_AUTH_MODE !== 'api' && (
              <p className="rounded-[var(--radius-md)] border border-line-border bg-surface-base p-3 text-xs text-ink-secondary">
                Dev sign-in: <span className="font-mono">operator@plant.local</span>{' '}
                / <span className="font-mono">Password1!</span> (other roles use the
                same password — see{' '}
                <code className="font-mono">src/lib/auth/dev-auth.ts</code>).
              </p>
            )}
          </form>

          <p className="mt-4 text-center text-xs text-ink-secondary">
            <Link to="/login" className="text-accent-industrial hover:underline">
              Plant quality platform
            </Link>
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
