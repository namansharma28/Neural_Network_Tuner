import { CheckCircle2, Database, FlaskConical, Layers, RefreshCw, TrendingDown } from 'lucide-react'

function MetricCard({ title, value, subtitle, icon: Icon, accentClass }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium text-slate-400">{title}</span>
        <div className={`rounded-lg p-2 ${accentClass}`}>
          <Icon className="h-4 w-4" />
        </div>
      </div>
      <div className="mt-3 text-2xl font-semibold tracking-tight text-white">{value}</div>
      <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
    </div>
  )
}

export default function DashboardPage({ summary, loading, error, onRefresh }) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-white">Dashboard</h2>
          <p className="mt-1 text-sm text-slate-400">
            Live overview of uploaded neural network models and optimization experiments.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          Failed to load dashboard metrics from backend: {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          title="Total Uploaded Models"
          value={summary ? summary.total_models : '—'}
          subtitle="Stored in local SQLite registry"
          icon={Layers}
          accentClass="bg-indigo-500/15 text-indigo-400"
        />
        <MetricCard
          title="Optimization Experiments"
          value={summary ? summary.total_experiments : '—'}
          subtitle="Total pruning, quantization & fine-tuning runs"
          icon={FlaskConical}
          accentClass="bg-sky-500/15 text-sky-400"
        />
        <MetricCard
          title="Successfully Optimized"
          value={summary ? summary.successful_experiments : '—'}
          subtitle="Completed without errors"
          icon={CheckCircle2}
          accentClass="bg-emerald-500/15 text-emerald-400"
        />
        <MetricCard
          title="Avg. Model Size Reduction"
          value={summary ? `${summary.avg_size_reduction_pct}%` : '—'}
          subtitle="Across completed experiments"
          icon={TrendingDown}
          accentClass="bg-amber-500/15 text-amber-400"
        />
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-slate-400" />
            <h3 className="text-sm font-semibold text-white">Recent Experiments</h3>
          </div>
          <span className="text-xs text-slate-500">
            {summary?.recent_experiments?.length ?? 0} shown
          </span>
        </div>

        {!summary || summary.recent_experiments.length === 0 ? (
          <div className="px-5 py-10 text-center">
            <p className="text-sm font-medium text-slate-300">No experiments recorded yet</p>
            <p className="mt-1 text-xs text-slate-500">
              Upload a trained PyTorch model and run an optimization pipeline once Phase 2–4 modules
              are enabled.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-5 py-3">Model</th>
                  <th className="px-5 py-3">Technique</th>
                  <th className="px-5 py-3">Status</th>
                  <th className="px-5 py-3">Size Reduction</th>
                  <th className="px-5 py-3">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {summary.recent_experiments.map((exp) => (
                  <tr key={exp.id} className="hover:bg-slate-800/40">
                    <td className="px-5 py-3 font-medium text-white">{exp.model_name}</td>
                    <td className="px-5 py-3 text-slate-300">{exp.technique}</td>
                    <td className="px-5 py-3 text-slate-300">{exp.status}</td>
                    <td className="px-5 py-3 text-slate-300">
                      {exp.size_reduction_pct != null ? `${exp.size_reduction_pct}%` : '—'}
                    </td>
                    <td className="px-5 py-3 text-xs text-slate-400">{exp.created_at}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
