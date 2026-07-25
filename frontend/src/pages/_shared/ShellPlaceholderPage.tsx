import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'

type ShellPlaceholderPageProps = {
  title: string
  description: string
  phase: string
}

export function ShellPlaceholderPage({
  title,
  description,
  phase,
}: ShellPlaceholderPageProps) {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="mt-1 max-w-2xl text-sm text-ink-secondary">{description}</p>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Coming in {phase}</CardTitle>
          <CardDescription>
            Navigation and layout are wired. This page will be implemented in the
            next milestone per the PRD roadmap.
          </CardDescription>
        </CardHeader>
        <CardContent className="text-sm text-ink-secondary">
          You can move between sections using the sidebar to verify role-aware
          navigation and routing.
        </CardContent>
      </Card>
    </div>
  )
}
