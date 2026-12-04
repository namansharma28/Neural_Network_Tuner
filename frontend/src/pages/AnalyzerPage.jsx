import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertCircle, Cpu, HardDrive, Layers, RefreshCw, Search } from 'lucide-react'
import { fetchModelDetail, reanalyzeModel } from '../services/api'

export default function AnalyzerPage({
  models,
  architectures,
  selectedModelId,
  onSelectModel,
  onModelsChanged,
}) {
  const [detail, setDetail] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [archOverride, setArchOverride] = useState('')
  const [reanalyzing, setReanalyzing] = useState(false)
  const [layerQuery, setLayerQuery] = useState('')

  const activeId = selectedModelId || models[0]?.id || null

  useEffect(() => {
    if (!activeId) {
      setDetail(null)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)

    fetchModelDetail(activeId)
      .then((res) => {
        if (!cancelled) setDetail(res)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load analysis.')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [activeId])

  const handleReanalyze = async () => {
    if (!activeId) return
    setReanalyzing(true)
    setError(null)
    try {
      const updated = await reanalyzeModel(activeId, archOverride)
      setDetail(updated)
      await onModelsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Re-analysis failed.')
    } finally {
      setReanalyzing(false)
    }
  }

  const analysis = detail?.analysis

  const filteredLayers = useMemo(() => {
    if (!analysis?.layers) return []
    const q = layerQuery.trim().toLowerCase()
    if (!q) return analysis.layers
    return analysis.layers.filter(
      (layer) =>
        layer.name.toLowerCase().includes(q) ||
        layer.layer_type.toLowerCase().includes(q)
    )
  }, [analysis, layerQuery])

  if (models.length === 0) {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight text-white">Model Analyzer</h2>
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No models available to analyze. Upload a PyTorch model in the <strong>Models</strong>{' '}
          page first.
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-white">Model Analyzer</h2>
          <p className="mt-1 text-sm text-slate-400">
            Inspect architecture, parameter distribution, weight shapes, and storage footprint.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={activeId ?? ''}
            onChange={(e) => onSelectModel(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.architecture || 'unknown'})
              </option>
            ))}
          </select>

          <select
            value={archOverride}
            onChange={(e) => setArchOverride(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            <option value="">Auto-detect architecture</option>
            {architectures.map((arch) => (
              <option key={arch.key} value={arch.key}>
                {arch.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={handleReanalyze}
            disabled={reanalyzing || loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${reanalyzing ? 'animate-spin' : ''}`} />
            Re-analyze
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {analysis?.notes && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>{analysis.notes}</span>
        </div>
      )}

      {loading || !analysis ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
          {loading ? 'Loading model analysis...' : 'Select a model to view its analysis.'}
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Total Parameters</span>
                <Cpu className="h-4 w-4 text-indigo-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {analysis.total_parameters.toLocaleString()}
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Trainable: {analysis.trainable_parameters.toLocaleString()} · Non-trainable:{' '}
                {analysis.non_trainable_parameters.toLocaleString()}
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Layers / Modules</span>
                <Layers className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">{analysis.num_layers}</div>
              <p className="mt-1 text-xs text-slate-500">
                Architecture: {analysis.architecture}
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Model Size</span>
                <HardDrive className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {analysis.disk_size_mb} MB
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Parameter memory: {analysis.param_memory_mb} MB
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Input Dimensions</span>
                <Cpu className="h-4 w-4 text-amber-400" />
              </div>
              <div className="mt-2 text-lg font-semibold text-white">
                {analysis.supported_input_dimensions
                  ? `[${analysis.supported_input_dimensions.join(', ')}]`
                  : 'Unspecified'}
              </div>
              <p className="mt-1 text-xs text-slate-500">Load mode: {analysis.load_mode}</p>
            </div>
          </div>

          {analysis.parameter_distribution.length > 0 && (
            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <h3 className="text-sm font-semibold text-white">
                Parameter Distribution by Layer Type
              </h3>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={analysis.parameter_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="layer_type" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        color: '#f8fafc',
                      }}
                    />
                    <Bar dataKey="params" fill="#6366f1" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          <section className="rounded-xl border border-slate-800 bg-slate-900/60">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
              <h3 className="text-sm font-semibold text-white">
                Layer-wise Breakdown ({filteredLayers.length})
              </h3>
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="text"
                  value={layerQuery}
                  onChange={(e) => setLayerQuery(e.target.value)}
                  placeholder="Filter layers..."
                  className="rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-9 pr-3 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <div className="max-h-96 overflow-y-auto">
              <table className="w-full text-left text-sm">
                <thead className="sticky top-0 border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-5 py-3">Layer Name</th>
                    <th className="px-5 py-3">Type</th>
                    <th className="px-5 py-3">Parameters</th>
                    <th className="px-5 py-3">Weight Shapes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {filteredLayers.map((layer) => (
                    <tr key={layer.name} className="hover:bg-slate-800/40">
                      <td className="px-5 py-2.5 font-mono text-xs text-slate-200">
                        {layer.name}
                      </td>
                      <td className="px-5 py-2.5 text-slate-300">{layer.layer_type}</td>
                      <td className="px-5 py-2.5 text-slate-300">
                        {layer.num_params.toLocaleString()}
                      </td>
                      <td className="px-5 py-2.5 font-mono text-xs text-slate-400">
                        {Object.keys(layer.weight_shapes).length > 0
                          ? Object.entries(layer.weight_shapes)
                              .map(([k, shape]) => `${k}: [${shape.join(', ')}]`)
                              .join(' · ')
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
