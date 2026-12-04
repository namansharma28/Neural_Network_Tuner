import { Clock } from 'lucide-react'

export default function PlaceholderPage({ title, phase, description }) {
  return (
    <div className="space-y-6">
      <div>
        <div className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 text-xs font-medium text-indigo-300">
          <Clock className="h-3.5 w-3.5" />
          Scheduled for {phase}
        </div>
        <h2 className="mt-3 text-2xl font-semibold tracking-tight text-white">{title}</h2>
        <p className="mt-1 text-sm text-slate-400">{description}</p>
      </div>

      <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center">
        <p className="text-sm font-medium text-slate-300">
          {title} is not implemented yet.
        </p>
        <p className="mt-1 text-xs text-slate-500">
          This module will be connected to real PyTorch backend services in {phase} according to{' '}
          <code>DEVELOPMENT_ROADMAP.md</code>.
        </p>
      </div>
    </div>
  )
}
