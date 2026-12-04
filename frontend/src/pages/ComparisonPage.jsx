import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ArrowDownRight, BarChart3, Download } from 'lucide-react'
import { fetchExperimentComparison, getOptimizedDownloadUrl } from '../services/api'

export default function ComparisonPage({
  experiments,
  selectedExperimentId,
  onSelectExperiment,
}) {
  const completedExperiments = experiments.filter((e) => e.status === 'completed')
  const activeId = selectedExperimentId || completedExperiments[0]?.id || null
  const [comparison, setComparison] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!activeId) {
      setComparison(null)
      return
    }
    let cancelled = false
    setLoading(true)
    setError(null)
    fetchExperimentComparison(activeId)
      .then((res) => {
        if (!cancelled) setComparison(res)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load comparison.')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [activeId])

  if (completedExperiments.length === 0) {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight text-white">Model Comparison</h2>
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No completed optimization experiments yet. Run an optimization in{' '}
          <strong>Optimization</strong> to compare original vs. optimized models.
        </div>
      </div>
    )
  }

  const exp = comparison?.experiment
  const chartData =
    comparison?.metrics
      ?.filter((m) => m.unit === 'MB' || m.unit === 'ms')
      .map((m) => ({
        name: m.metric,
        Original: m.original ?? 0,
        Optimized: m.optimized ?? 0,
      })) || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-white">Model Comparison</h2>
          <p className="mt-1 text-sm text-slate-400">
            Side-by-side comparison of original vs. optimized model metrics.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={activeId ?? ''}
            onChange={(e) => onSelectExperiment(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            {completedExperiments.map((item) => (
              <option key={item.id} value={item.id}>
                #{item.id} · {item.model_name} ({item.technique.replace('_', ' ')})
              </option>
            ))}
          </select>

          {exp?.has_artifact && (
            <a
              href={getOptimizedDownloadUrl(exp.id)}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-emerald-500"
            >
              <Download className="h-4 w-4" />
              Download Artifact
            </a>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {loading || !comparison ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
          Loading comparison...
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="text-xs text-slate-400">Model Size Reduction</div>
              <div className="mt-2 flex items-center gap-2 text-2xl font-semibold text-white">
                {comparison.size_reduction_pct ?? 0}%
                <ArrowDownRight className="h-5 w-5 text-emerald-400" />
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Technique: {exp.technique.replace('_', ' ')}
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="text-xs text-slate-400">Latency Improvement</div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {comparison.latency_speedup_pct != null
                  ? `${comparison.latency_speedup_pct}%`
                  : 'N/A'}
              </div>
              <p className="mt-1 text-xs text-slate-500">
                {exp.original_latency_ms ?? '—'} ms → {exp.optimized_latency_ms ?? '—'} ms
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="text-xs text-slate-400">Completed At</div>
              <div className="mt-2 text-lg font-semibold text-white">
                {exp.completed_at || exp.created_at}
              </div>
              <p className="mt-1 text-xs text-slate-500">Model: {exp.model_name}</p>
            </div>
          </div>

          {chartData.length > 0 && (
            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <BarChart3 className="h-4 w-4 text-indigo-400" />
                Original vs. Optimized Size & Latency
              </div>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        color: '#f8fafc',
                      }}
                    />
                    <Legend />
                    <Bar dataKey="Original" fill="#64748b" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="Optimized" fill="#6366f1" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          <section className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-5 py-3">Metric</th>
                  <th className="px-5 py-3">Original</th>
                  <th className="px-5 py-3">Optimized</th>
                  <th className="px-5 py-3">Improvement</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {comparison.metrics.map((row) => (
                  <tr key={row.metric} className="hover:bg-slate-800/40">
                    <td className="px-5 py-3 font-medium text-white">{row.metric}</td>
                    <td className="px-5 py-3 text-slate-300">
                      {row.original != null ? row.original.toLocaleString() : '—'}
                    </td>
                    <td className="px-5 py-3 text-slate-300">
                      {row.optimized != null ? row.optimized.toLocaleString() : '—'}
                    </td>
                    <td className="px-5 py-3 font-medium text-emerald-400">
                      {row.improvement_pct != null ? `${row.improvement_pct}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  )
}
