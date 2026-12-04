import {
  Activity,
  BarChart3,
  Cpu,
  FileText,
  Gauge,
  History,
  Layers,
  LayoutDashboard,
  Settings,
  Sliders,
} from 'lucide-react'

export const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, phase: 'Phase 1' },
  { id: 'models', label: 'Models', icon: Layers, phase: 'Phase 2' },
  { id: 'analyzer', label: 'Model Analyzer', icon: Cpu, phase: 'Phase 2' },
  { id: 'profiler', label: 'Performance Profiler', icon: Gauge, phase: 'Phase 3' },
  { id: 'optimization', label: 'Optimization', icon: Sliders, phase: 'Phase 4' },
  { id: 'comparison', label: 'Model Comparison', icon: BarChart3, phase: 'Phase 5' },
  { id: 'history', label: 'Experiment History', icon: History, phase: 'Phase 5' },
  { id: 'reports', label: 'Reports', icon: FileText, phase: 'Phase 6' },
  { id: 'settings', label: 'Settings', icon: Settings, phase: 'Phase 6' },
]

export default function DashboardLayout({ activePage, onNavigate, health, healthError, children }) {
  const isConnected = health?.status === 'ok'

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside className="flex w-64 flex-col border-r border-slate-800 bg-slate-900/70">
        <div className="flex items-center gap-3 border-b border-slate-800 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-400">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-white">
              Neural Network Tuner
            </h1>
            <p className="text-xs text-slate-400">Model Optimization Suite</p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const isActive = activePage === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                  isActive
                    ? 'bg-indigo-500/15 font-medium text-indigo-300'
                    : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  {item.label}
                </span>
                {item.id !== 'dashboard' && (
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                    {item.phase}
                  </span>
                )}
              </button>
            )
          })}
        </nav>

        <div className="border-t border-slate-800 p-4">
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Backend Engine</span>
              <span
                className={`inline-flex items-center gap-1.5 font-medium ${
                  isConnected ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    isConnected ? 'bg-emerald-400' : 'bg-rose-400'
                  }`}
                />
                {isConnected ? 'Connected' : 'Offline'}
              </span>
            </div>
            {health?.version && (
              <p className="mt-1 text-[11px] text-slate-500">
                API v{health.version} · SQLite {health.database}
              </p>
            )}
            {healthError && (
              <p className="mt-1 text-[11px] text-rose-400">
                Unable to reach FastAPI backend
              </p>
            )}
          </div>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto p-6 lg:p-8">{children}</main>
    </div>
  )
}
