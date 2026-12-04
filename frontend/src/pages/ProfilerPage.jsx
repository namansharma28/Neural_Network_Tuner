import { useEffect, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Cpu, Gauge, HardDrive, Play, Zap } from 'lucide-react'
import { fetchModelProfile, runModelProfile } from '../services/api'

function formatLargeNumber(num) {
  if (num == null) return 'N/A'
  if (num >= 1e9) return `${(num / 1e9).toFixed(2)} G`
  if (num >= 1e6) return `${(num / 1e6).toFixed(2)} M`
  if (num >= 1e3) return `${(num / 1e3).toFixed(2)} K`
  return num.toLocaleString()
}

export default function ProfilerPage({ models, architectures = [], selectedModelId, onSelectModel }) {
  const activeId = selectedModelId || models[0]?.id || null
  const activeModel = models.find((m) => m.id === activeId) || null
  const isRawStateDict = activeModel?.architecture === 'state_dict (unspecified)'
  const isTorchScript = activeModel?.architecture === 'torchscript'
  const archSpec = architectures.find((a) => a.key === activeModel?.architecture) || null
  const [profile, setProfile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  const [inputShapeText, setInputShapeText] = useState('')
  const [warmupRuns, setWarmupRuns] = useState(5)
  const [benchmarkRuns, setBenchmarkRuns] = useState(20)
  const [device, setDevice] = useState('auto')

  useEffect(() => {
    if (!activeId) {
      setProfile(null)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)

    fetchModelProfile(activeId)
      .then((res) => {
        if (!cancelled) {
          setProfile(res)
          if (res?.input_shape) {
            setInputShapeText(res.input_shape.join(', '))
          } else if (archSpec?.input_shape) {
            setInputShapeText(archSpec.input_shape.join(', '))
          } else {
            setInputShapeText('')
          }
        }
      })
      .catch(() => {
        if (!cancelled) {
          setProfile(null)
          setInputShapeText(archSpec?.input_shape ? archSpec.input_shape.join(', ') : '')
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [activeId])

  const handleRunProfile = async (e) => {
    e.preventDefault()
    if (!activeId) return

    let parsedShape = null
    if (inputShapeText.trim()) {
      parsedShape = inputShapeText
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isInteger(n) && n > 0)
      if (parsedShape.length < 2) {
        setError('Input shape must be comma-separated positive integers, e.g. 1, 3, 224, 224')
        return
      }
    }

    setRunning(true)
    setError(null)
    try {
      const result = await runModelProfile(activeId, {
        input_shape: parsedShape,
        warmup_runs: Number(warmupRuns),
        benchmark_runs: Number(benchmarkRuns),
        device,
      })
      setProfile(result)
      setInputShapeText(result.input_shape.join(', '))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Profiling failed.')
    } finally {
      setRunning(false)
    }
  }

  if (models.length === 0) {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight text-white">Performance Profiler</h2>
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No models available. Upload a model in <strong>Models</strong> first to run performance
          profiling.
        </div>
      </div>
    )
  }

  const chartData =
    profile?.run_latencies_ms?.map((lat, idx) => ({
      run: idx + 1,
      latency_ms: lat,
    })) || []

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-white">Performance Profiler</h2>
        <p className="mt-1 text-sm text-slate-400">
          Measure real inference latency, throughput, memory usage, and estimated MACs/FLOPs.
        </p>
      </div>

      <form
        onSubmit={handleRunProfile}
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-5">
          <div className="lg:col-span-2">
            <label className="block text-xs font-medium text-slate-400">Target Model</label>
            <select
              value={activeId ?? ''}
              onChange={(e) => onSelectModel(Number(e.target.value))}
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.architecture || 'unknown'})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400">
              {isTorchScript ? 'Input Shape (required)' : 'Input Shape (optional)'}
            </label>
            <input
              type="text"
              value={inputShapeText}
              onChange={(e) => setInputShapeText(e.target.value)}
              placeholder={isTorchScript ? 'e.g. 1, 1, 28, 28' : 'e.g. 1, 3, 224, 224'}
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400">
              Warmup / Timed Runs
            </label>
            <div className="mt-1.5 flex gap-2">
              <input
                type="number"
                min={0}
                max={100}
                value={warmupRuns}
                onChange={(e) => setWarmupRuns(e.target.value)}
                className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
              <input
                type="number"
                min={1}
                max={500}
                value={benchmarkRuns}
                onChange={(e) => setBenchmarkRuns(e.target.value)}
                className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400">Device</label>
            <select
              value={device}
              onChange={(e) => setDevice(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              <option value="auto">Auto (CUDA if available)</option>
              <option value="cpu">CPU</option>
              <option value="cuda">CUDA GPU</option>
            </select>
          </div>
        </div>

        {isRawStateDict && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            This model was uploaded as a raw <code>state_dict</code> without an architecture. Open{' '}
            <strong>Model Analyzer</strong>, select the matching architecture, and click{' '}
            <strong>Re-analyze</strong> before benchmarking.
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={running || isRawStateDict}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {running ? 'Benchmarking...' : 'Run Benchmark'}
          </button>
        </div>
      </form>

      {loading ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
          Loading saved profile...
        </div>
      ) : !profile ? (
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No benchmark recorded yet for this model. Click <strong>Run Benchmark</strong> above.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Average Latency</span>
                <Gauge className="h-4 w-4 text-indigo-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {profile.avg_latency_ms} ms
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Median: {profile.median_latency_ms} ms · Min/Max: {profile.min_latency_ms} /{' '}
                {profile.max_latency_ms} ms
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Throughput</span>
                <Zap className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {profile.throughput_fps} pred/s
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Input shape: [{profile.input_shape.join(', ')}]
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Compute (MACs / FLOPs)</span>
                <Cpu className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {formatLargeNumber(profile.estimated_flops)} FLOPs
              </div>
              <p className="mt-1 text-xs text-slate-500">
                MACs: {formatLargeNumber(profile.estimated_macs)} · Params:{' '}
                {profile.total_parameters.toLocaleString()}
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Peak Memory ({profile.device.toUpperCase()})</span>
                <HardDrive className="h-4 w-4 text-amber-400" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-white">
                {profile.peak_memory_mb != null ? `${profile.peak_memory_mb} MB` : 'N/A'}
              </div>
              <p className="mt-1 text-xs text-slate-500">{profile.memory_note}</p>
            </div>
          </div>

          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">
                Per-Run Inference Latency ({profile.benchmark_runs} runs)
              </h3>
              <span className="text-xs text-slate-400">
                {profile.hardware_name} · PyTorch {profile.torch_version}
              </span>
            </div>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="run" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} unit=" ms" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      color: '#f8fafc',
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="latency_ms"
                    stroke="#6366f1"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
