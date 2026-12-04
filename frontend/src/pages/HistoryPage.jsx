import { useState } from 'react'
import { BarChart3, Download, Trash2 } from 'lucide-react'
import { deleteExperiment, getOptimizedDownloadUrl } from '../services/api'

export default function HistoryPage({
  experiments,
  onViewComparison,
  onExperimentsChanged,
}) {
  const [statusFilter, setStatusFilter] = useState('all')
  const [deletingId, setDeletingId] = useState(null)
  const [error, setError] = useState(null)

  const filtered =
    statusFilter === 'all'
      ? experiments
      : experiments.filter((e) => e.status === statusFilter)

  const handleDelete = async (id) => {
    setDeletingId(id)
    setError(null)
    try {
      await deleteExperiment(id)
      await onExperimentsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete experiment.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-white">Experiment History</h2>
          <p className="mt-1 text-sm text-slate-400">
            Review past optimization experiments, configurations, and outcomes.
          </p>
        </div>

        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
        >
          <option value="all">All Statuses</option>
          <option value="completed">Completed</option>
          <option value="running">Running</option>
          <option value="pending">Pending</option>
          <option value="failed">Failed</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
        {filtered.length === 0 ? (
          <div className="px-5 py-10 text-center text-sm text-slate-400">
            No optimization experiments found.
          </div>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-5 py-3">ID</th>
                <th className="px-5 py-3">Model</th>
                <th className="px-5 py-3">Technique</th>
                <th className="px-5 py-3">Status</th>
                <th className="px-5 py-3">Size Reduction</th>
                <th className="px-5 py-3">Latency (ms)</th>
                <th className="px-5 py-3">Created</th>
                <th className="px-5 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {filtered.map((exp) => (
                <tr key={exp.id} className="hover:bg-slate-800/40">
                  <td className="px-5 py-3 font-mono text-xs text-slate-400">#{exp.id}</td>
                  <td className="px-5 py-3 font-medium text-white">{exp.model_name}</td>
                  <td className="px-5 py-3 text-slate-300">{exp.technique.replace('_', ' ')}</td>
                  <td className="px-5 py-3">
                    <span
                      className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                        exp.status === 'completed'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : exp.status === 'failed'
                            ? 'bg-rose-500/15 text-rose-300'
                            : 'bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {exp.status}
                    </span>
                  </td>
                  <td className="px-5 py-3 text-slate-300">
                    {exp.size_reduction_pct != null ? `${exp.size_reduction_pct}%` : '—'}
                  </td>
                  <td className="px-5 py-3 text-slate-300">
                    {exp.original_latency_ms != null && exp.optimized_latency_ms != null
                      ? `${exp.original_latency_ms} → ${exp.optimized_latency_ms}`
                      : '—'}
                  </td>
                  <td className="px-5 py-3 text-xs text-slate-400">{exp.created_at}</td>
                  <td className="px-5 py-3 text-right">
                    <div className="inline-flex items-center gap-2">
                      {exp.status === 'completed' && (
                        <button
                          type="button"
                          onClick={() => onViewComparison(exp.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20"
                        >
                          <BarChart3 className="h-3.5 w-3.5" />
                          Compare
                        </button>
                      )}
                      {exp.has_artifact && (
                        <a
                          href={getOptimizedDownloadUrl(exp.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Model
                        </a>
                      )}
                      <button
                        type="button"
                        disabled={deletingId === exp.id}
                        onClick={() => handleDelete(exp.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  )
}
