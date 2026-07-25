import type { SessionUser, UserRole } from '@/lib/schemas/api'

const DEV_PASSWORD = 'Password1!'

type DevAccount = SessionUser & { password: string }

/** Mock accounts for Phase 1 until backend JWT auth ships. */
export const DEV_ACCOUNTS: DevAccount[] = [
  {
    id: 'u-op-1',
    name: 'Alex Rivera',
    email: 'operator@plant.local',
    password: DEV_PASSWORD,
    role: 'operator',
    assignedLines: ['bottle'],
    assignedStation: 'Line A — Station 1',
  },
  {
    id: 'u-qe-1',
    name: 'Priya Nair',
    email: 'qe@plant.local',
    password: DEV_PASSWORD,
    role: 'quality_engineer',
    assignedLines: ['bottle', 'cable', 'leather'],
  },
  {
    id: 'u-sup-1',
    name: 'Marcus Chen',
    email: 'supervisor@plant.local',
    password: DEV_PASSWORD,
    role: 'supervisor',
    assignedLines: ['bottle', 'cable'],
  },
  {
    id: 'u-mgr-1',
    name: 'Elena Vogt',
    email: 'manager@plant.local',
    password: DEV_PASSWORD,
    role: 'manager',
    assignedLines: [],
  },
  {
    id: 'u-adm-1',
    name: 'Jordan Lee',
    email: 'admin@plant.local',
    password: DEV_PASSWORD,
    role: 'admin',
    assignedLines: [],
  },
]

export function authenticateDevUser(
  email: string,
  password: string,
): SessionUser | null {
  const account = DEV_ACCOUNTS.find(
    (entry) =>
      entry.email.toLowerCase() === email.trim().toLowerCase() &&
      entry.password === password,
  )
  if (!account) return null
  const { password: _pw, ...user } = account
  return user
}

export function roleRank(role: UserRole): number {
  const order: UserRole[] = [
    'operator',
    'quality_engineer',
    'supervisor',
    'manager',
    'admin',
  ]
  return order.indexOf(role)
}
