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
import { CheckCircle2, Download, GitMerge, Play, Sliders, Upload } from 'lucide-react'
import {
  fetchDatasets,
  fetchExperimentDetail,
  getOptimizedDownloadUrl,
  runOptimization,
  uploadDataset,
} from '../services/api'

const TECHNIQUES = [
  {
    key: 'unstructured_pruning',
    label: 'Unstructured Pruning',
    desc: 'Zeroes out low-magnitude individual weights (L1/global) to increase sparsity.',
  },
  {
    key: 'structured_pruning',
    label: 'Structured Pruning',
    desc: 'Prunes entire channels/neurons and physically compacts eligible Sequential layers.',
  },
  {
    key: 'quantization',
    label: 'Quantization (INT8)',
    desc: 'Reduces FP32 weights/activations to INT8 via Dynamic or Static PTQ.',
  },
  {
    key: 'fine_tuning',
    label: 'Fine-Tuning',
    desc: 'Runs recovery training epochs with configurable optimizer and learning rate.',
  },
  {
    key: 'chained_pipeline',
    label: 'Chained Pipeline',
    desc: 'Run Prune → Fine-Tune → Quantize end-to-end in a single workflow.',
  },
]

function formatBytes(bytes) {
  if (bytes == null) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function OptimizationPage({
  models,
  experiments = [],
  selectedModelId,
  onSelectModel,
  onOptimizationCompleted,
}) {
  const activeId = selectedModelId || models[0]?.id || null
  const activeModel = models.find((m) => m.id === activeId) || null
  const isUnsupportedForOpt =
    activeModel?.architecture === 'state_dict (unspecified)' ||
    activeModel?.architecture === 'torchscript'

  // Eligible completed .pth experiments for step-by-step chaining
  const chainableExperiments = experiments.filter(
    (e) =>
      e.model_id === activeId &&
      e.status === 'completed' &&
      e.has_artifact &&
      (e.technique === 'unstructured_pruning' || e.technique === 'fine_tuning')
  )

  const [sourceExperimentId, setSourceExperimentId] = useState('')
  const [technique, setTechnique] = useState('unstructured_pruning')

  // Chained pipeline toggles
  const [pipelinePruningType, setPipelinePruningType] = useState('unstructured_pruning')
  const [pipelineFineTune, setPipelineFineTune] = useState(true)
  const [pipelineQuantize, setPipelineQuantize] = useState(true)

  // Pruning
  const [amount, setAmount] = useState(0.3)
  const [pruningMethod, setPruningMethod] = useState('l1_global')
  const [targetLayers, setTargetLayers] = useState('all')
  const [normOrder, setNormOrder] = useState(1)
  const [physicallyCompact, setPhysicallyCompact] = useState(true)

  // Quantization
  const [quantMode, setQuantMode] = useState('dynamic_int8')
  const [calibrationBatches, setCalibrationBatches] = useState(4)

  // Fine-tuning & dataset
  const [datasetSource, setDatasetSource] = useState('synthetic_demo')
  const [datasets, setDatasets] = useState([])
  const [datasetFilename, setDatasetFilename] = useState('')
  const [uploadingDs, setUploadingDs] = useState(false)
  const [epochs, setEpochs] = useState(3)
  const [learningRate, setLearningRate] = useState(0.001)
  const [batchSize, setBatchSize] = useState(16)
  const [optimizerName, setOptimizerName] = useState('adam')

  const [submitting, setSubmitting] = useState(false)
  const [activeExp, setActiveExp] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetchDatasets()
      .then((list) => {
        setDatasets(list)
        if (list.length > 0 && !datasetFilename) {
          setDatasetFilename(list[0].filename)
        }
      })
      .catch(() => {})
  }, [])

  // Poll running experiment (including live epoch history)
  useEffect(() => {
    if (!activeExp || (activeExp.status !== 'pending' && activeExp.status !== 'running')) {
      return undefined
    }

    const timer = setInterval(async () => {
      try {
        const updated = await fetchExperimentDetail(activeExp.id)
        setActiveExp(updated)
        if (updated.status === 'completed' || updated.status === 'failed') {
          clearInterval(timer)
          if (updated.status === 'completed' && onOptimizationCompleted) {
            onOptimizationCompleted()
          }
        }
      } catch {
        clearInterval(timer)
      }
    }, 800)

    return () => clearInterval(timer)
  }, [activeExp, onOptimizationCompleted])

  const handleDatasetUpload = async (file) => {
    if (!file) return
    setUploadingDs(true)
    setError(null)
    try {
      const uploaded = await uploadDataset(file)
      const list = await fetchDatasets()
      setDatasets(list)
      setDatasetFilename(uploaded.filename)
      setDatasetSource('uploaded')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset upload failed.')
    } finally {
      setUploadingDs(false)
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!activeId) return
    setSubmitting(true)
    setError(null)
    setActiveExp(null)

    try {
      const exp = await runOptimization({
        model_id: activeId,
        source_experiment_id: sourceExperimentId ? Number(sourceExperimentId) : null,
        technique,
        pipeline_pruning_type: pipelinePruningType,
        pipeline_fine_tune: pipelineFineTune,
        pipeline_quantize: pipelineQuantize,
        amount: Number(amount),
        pruning_method: pruningMethod,
        target_layers: targetLayers,
        norm_order: Number(normOrder),
        physically_compact: physicallyCompact,
        quantization_mode: quantMode,
        calibration_batches: Number(calibrationBatches),
        dataset_source: datasetSource,
        dataset_filename: datasetSource === 'uploaded' ? datasetFilename : null,
        epochs: Number(epochs),
        learning_rate: Number(learningRate),
        batch_size: Number(batchSize),
        optimizer_name: optimizerName,
      })
      setActiveExp(exp)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start optimization.')
    } finally {
      setSubmitting(false)
    }
  }

  if (models.length === 0) {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight text-white">Optimization</h2>
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No models available. Upload a <code>state_dict</code> model paired with a supported
          architecture in <strong>Models</strong> first.
        </div>
      </div>
    )
  }

  const isRunning =
    submitting || activeExp?.status === 'pending' || activeExp?.status === 'running'
  const showPruning =
    technique === 'unstructured_pruning' ||
    technique === 'structured_pruning' ||
    (technique === 'chained_pipeline' && pipelinePruningType !== 'none')
  const showFineTuning =
    technique === 'fine_tuning' || (technique === 'chained_pipeline' && pipelineFineTune)
  const showQuantization =
    technique === 'quantization' || (technique === 'chained_pipeline' && pipelineQuantize)

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-white">Optimization</h2>
        <p className="mt-1 text-sm text-slate-400">
          Run single optimization techniques or a chained Prune → Fine-Tune → Quantize pipeline.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-6"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-slate-400">Target Model</label>
            <select
              value={activeId ?? ''}
              onChange={(e) => {
                onSelectModel(Number(e.target.value))
                setSourceExperimentId('')
              }}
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
              Starting Checkpoint (optional chaining)
            </label>
            <select
              value={sourceExperimentId}
              onChange={(e) => setSourceExperimentId(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Original Uploaded Model</option>
              {chainableExperiments.map((exp) => (
                <option key={exp.id} value={exp.id}>
                  Experiment #{exp.id} ({exp.technique.replace('_', ' ')})
                </option>
              ))}
            </select>
          </div>
        </div>

        {isUnsupportedForOpt && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            {activeModel?.architecture === 'torchscript'
              ? 'TorchScript archives cannot be pruned, quantized, or fine-tuned directly. Upload a state_dict paired with a supported architecture (e.g., resnet18_state_dict.pth).'
              : 'Raw state_dict models need a matching architecture before optimization. Select one in Model Analyzer first.'}
          </div>
        )}

        <div>
          <label className="block text-xs font-medium text-slate-400 mb-2">
            Optimization Technique
          </label>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {TECHNIQUES.map((t) => {
              const selected = technique === t.key
              const Icon = t.key === 'chained_pipeline' ? GitMerge : Sliders
              return (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setTechnique(t.key)}
                  className={`rounded-xl border p-4 text-left transition ${
                    selected
                      ? 'border-indigo-500 bg-indigo-500/15'
                      : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold text-white">
                    <Icon className="h-4 w-4 shrink-0 text-indigo-400" />
                    {t.label}
                  </div>
                  <p className="mt-1.5 text-xs text-slate-400">{t.desc}</p>
                </button>
              )
            })}
          </div>
        </div>

        {technique === 'chained_pipeline' && (
          <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/5 p-4 grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-300">
                Stage 1: Pruning
              </label>
              <select
                value={pipelinePruningType}
                onChange={(e) => setPipelinePruningType(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="unstructured_pruning">Unstructured Pruning</option>
                <option value="structured_pruning">Structured Pruning</option>
                <option value="none">Skip Pruning</option>
              </select>
            </div>
            <div className="flex items-center gap-2 pt-5">
              <input
                id="pipe-ft"
                type="checkbox"
                checked={pipelineFineTune}
                onChange={(e) => setPipelineFineTune(e.target.checked)}
                className="h-4 w-4 accent-indigo-500"
              />
              <label htmlFor="pipe-ft" className="text-sm text-slate-200">
                Stage 2: Fine-Tuning Recovery
              </label>
            </div>
            <div className="flex items-center gap-2 pt-5">
              <input
                id="pipe-quant"
                type="checkbox"
                checked={pipelineQuantize}
                onChange={(e) => setPipelineQuantize(e.target.checked)}
                className="h-4 w-4 accent-indigo-500"
              />
              <label htmlFor="pipe-quant" className="text-sm text-slate-200">
                Stage 3: INT8 Quantization
              </label>
            </div>
          </div>
        )}

        {showPruning && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-400">
                Pruning Ratio ({Math.round(amount * 100)}%)
              </label>
              <input
                type="range"
                min="0.05"
                max="0.9"
                step="0.05"
                value={amount}
                onChange={(e) => setAmount(e.target.value)}
                className="mt-2 w-full accent-indigo-500"
              />
            </div>

            {(technique === 'unstructured_pruning' ||
              (technique === 'chained_pipeline' &&
                pipelinePruningType === 'unstructured_pruning')) && (
              <>
                <div>
                  <label className="block text-xs font-medium text-slate-400">Method</label>
                  <select
                    value={pruningMethod}
                    onChange={(e) => setPruningMethod(e.target.value)}
                    className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                  >
                    <option value="l1_global">Global L1 Magnitude</option>
                    <option value="l1_local">Local L1 Unstructured</option>
                    <option value="random_local">Random Unstructured</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-400">
                    Eligible Layers
                  </label>
                  <select
                    value={targetLayers}
                    onChange={(e) => setTargetLayers(e.target.value)}
                    className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                  >
                    <option value="all">All (Conv2d & Linear)</option>
                    <option value="conv2d">Conv2d Only</option>
                    <option value="linear">Linear Only</option>
                  </select>
                </div>
              </>
            )}

            {(technique === 'structured_pruning' ||
              (technique === 'chained_pipeline' &&
                pipelinePruningType === 'structured_pruning')) && (
              <>
                <div>
                  <label className="block text-xs font-medium text-slate-400">
                    Importance Norm
                  </label>
                  <select
                    value={normOrder}
                    onChange={(e) => setNormOrder(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                  >
                    <option value={1}>L1 Norm</option>
                    <option value={2}>L2 Norm</option>
                  </select>
                </div>
                <div className="flex items-center gap-2 pt-6">
                  <input
                    id="compact-toggle"
                    type="checkbox"
                    checked={physicallyCompact}
                    onChange={(e) => setPhysicallyCompact(e.target.checked)}
                    className="h-4 w-4 accent-indigo-500"
                  />
                  <label htmlFor="compact-toggle" className="text-sm text-slate-300">
                    Physically compact Sequential layers
                  </label>
                </div>
              </>
            )}
          </div>
        )}

        {showQuantization && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-slate-400">Quantization Mode</label>
              <select
                value={quantMode}
                onChange={(e) => setQuantMode(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="dynamic_int8">Dynamic INT8 (Linear / RNN layers)</option>
                <option value="static_int8">Static INT8 PTQ (with calibration)</option>
              </select>
            </div>
            {quantMode === 'static_int8' && (
              <div>
                <label className="block text-xs font-medium text-slate-400">
                  Calibration Batches
                </label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={calibrationBatches}
                  onChange={(e) => setCalibrationBatches(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            )}
          </div>
        )}

        {showFineTuning && (
          <div className="space-y-4 rounded-lg border border-slate-800 bg-slate-950/40 p-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div>
                <label className="block text-xs font-medium text-slate-400">
                  Fine-Tuning Dataset
                </label>
                <select
                  value={datasetSource}
                  onChange={(e) => setDatasetSource(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="synthetic_demo">Synthetic Demonstration Dataset</option>
                  <option value="uploaded">Uploaded Dataset (.npz / .pt)</option>
                </select>
              </div>

              {datasetSource === 'uploaded' && (
                <>
                  <div>
                    <label className="block text-xs font-medium text-slate-400">
                      Select Uploaded Dataset
                    </label>
                    <select
                      value={datasetFilename}
                      onChange={(e) => setDatasetFilename(e.target.value)}
                      className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                    >
                      {datasets.length === 0 && <option value="">No datasets uploaded</option>}
                      {datasets.map((ds) => (
                        <option key={ds.filename} value={ds.filename}>
                          {ds.filename} ({formatBytes(ds.size_bytes)})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-400">
                      Upload New Dataset (.npz / .pt with X, y)
                    </label>
                    <label className="mt-1.5 inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-slate-600 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-indigo-400">
                      <Upload className="h-3.5 w-3.5" />
                      {uploadingDs ? 'Uploading...' : 'Choose .npz / .pt file'}
                      <input
                        type="file"
                        accept=".npz,.pt,.pth"
                        className="hidden"
                        onChange={(e) => handleDatasetUpload(e.target.files?.[0])}
                      />
                    </label>
                  </div>
                </>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
              <div>
                <label className="block text-xs font-medium text-slate-400">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={epochs}
                  onChange={(e) => setEpochs(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-400">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  value={learningRate}
                  onChange={(e) => setLearningRate(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-400">Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={512}
                  value={batchSize}
                  onChange={(e) => setBatchSize(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-400">Optimizer</label>
                <select
                  value={optimizerName}
                  onChange={(e) => setOptimizerName(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="adam">Adam</option>
                  <option value="sgd">SGD (Momentum 0.9)</option>
                </select>
              </div>
            </div>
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
            disabled={isRunning || isUnsupportedForOpt}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {isRunning ? 'Optimizing...' : 'Start Optimization'}
          </button>
        </div>
      </form>

      {activeExp && (
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {activeExp.status === 'completed' && (
                <CheckCircle2 className="h-5 w-5 text-emerald-400" />
              )}
              <h3 className="text-base font-semibold text-white">
                Experiment #{activeExp.id} · {activeExp.technique.replace('_', ' ')} (
                {activeExp.status})
              </h3>
            </div>
            {activeExp.status === 'completed' && activeExp.has_artifact && (
              <a
                href={getOptimizedDownloadUrl(activeExp.id)}
                className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-emerald-500"
              >
                <Download className="h-4 w-4" />
                Download Optimized Model
              </a>
            )}
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-slate-400">
              <span>Progress</span>
              <span>{activeExp.progress_pct}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all ${
                  activeExp.status === 'failed' ? 'bg-rose-500' : 'bg-indigo-500'
                }`}
                style={{ width: `${activeExp.progress_pct}%` }}
              />
            </div>
          </div>

          {activeExp.error_message && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
              {activeExp.error_message}
            </div>
          )}

          {activeExp.result?.history?.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Live Training & Validation Loss</span>
                <span>{activeExp.result.history.length} epoch(s) recorded</span>
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeExp.result.history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        color: '#f8fafc',
                      }}
                    />
                    <Line type="monotone" dataKey="train_loss" stroke="#6366f1" name="Train Loss" />
                    <Line type="monotone" dataKey="val_loss" stroke="#10b981" name="Val Loss" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {activeExp.status === 'completed' && (
            <>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                  <div className="text-xs text-slate-400">Original → Optimized Size</div>
                  <div className="mt-1 text-lg font-semibold text-white">
                    {formatBytes(activeExp.original_size_bytes)} →{' '}
                    {formatBytes(activeExp.optimized_size_bytes)}
                  </div>
                  <div className="text-xs text-emerald-400">
                    {activeExp.size_reduction_pct}% size change
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                  <div className="text-xs text-slate-400">Latency (CPU Avg)</div>
                  <div className="mt-1 text-lg font-semibold text-white">
                    {activeExp.original_latency_ms ?? '—'} ms →{' '}
                    {activeExp.optimized_latency_ms ?? '—'} ms
                  </div>
                </div>

                {activeExp.result?.sparsity_pct != null && (
                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                    <div className="text-xs text-slate-400">Weight Sparsity</div>
                    <div className="mt-1 text-lg font-semibold text-white">
                      {activeExp.result.sparsity_pct}%
                    </div>
                    <div className="text-xs text-slate-400">
                      Nonzero: {activeExp.result.remaining_nonzero_params?.toLocaleString()} /{' '}
                      {activeExp.result.original_nonzero_params?.toLocaleString()}
                    </div>
                  </div>
                )}

                {activeExp.result?.optimized_precision && (
                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                    <div className="text-xs text-slate-400">Precision</div>
                    <div className="mt-1 text-lg font-semibold text-white">
                      {activeExp.result.original_precision.toUpperCase()} →{' '}
                      {activeExp.result.optimized_precision.toUpperCase()}
                    </div>
                  </div>
                )}
              </div>

              {activeExp.result?.note && (
                <p className="rounded-lg border border-slate-800 bg-slate-950/40 px-4 py-3 text-xs text-slate-300">
                  {activeExp.result.note}
                </p>
              )}
            </>
          )}
        </section>
      )}
    </div>
  )
}
