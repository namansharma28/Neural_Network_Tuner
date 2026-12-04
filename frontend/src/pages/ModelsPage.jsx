import { useRef, useState } from 'react'
import { CheckCircle2, Cpu, FileUp, Trash2, UploadCloud } from 'lucide-react'
import { deleteModel, uploadModel } from '../services/api'

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function ModelsPage({
  models,
  architectures,
  onModelsChanged,
  onInspectModel,
}) {
  const fileInputRef = useRef(null)
  const [selectedFile, setSelectedFile] = useState(null)
  const [modelName, setModelName] = useState('')
  const [architecture, setArchitecture] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState(null)
  const [successMsg, setSuccessMsg] = useState(null)
  const [deletingId, setDeletingId] = useState(null)

  const handleFileSelect = (file) => {
    if (!file) return
    setSelectedFile(file)
    setError(null)
    setSuccessMsg(null)
    if (!modelName) {
      setModelName(file.name.replace(/\.(pt|pth)$/i, ''))
    }
  }

  const handleUpload = async (e) => {
    e.preventDefault()
    if (!selectedFile) {
      setError('Please select a .pt or .pth PyTorch model file first.')
      return
    }

    setUploading(true)
    setProgress(0)
    setError(null)
    setSuccessMsg(null)

    try {
      const created = await uploadModel({
        file: selectedFile,
        name: modelName.trim(),
        architecture,
        onProgress: setProgress,
      })
      setSuccessMsg(`Uploaded and analyzed "${created.name}" successfully.`)
      setSelectedFile(null)
      setModelName('')
      setArchitecture('')
      if (fileInputRef.current) fileInputRef.current.value = ''
      await onModelsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setUploading(false)
    }
  }

  const handleDelete = async (id, name) => {
    setDeletingId(id)
    setError(null)
    try {
      await deleteModel(id)
      setSuccessMsg(`Removed "${name}".`)
      await onModelsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete model.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-white">Models</h2>
        <p className="mt-1 text-sm text-slate-400">
          Upload trained PyTorch models (<code>.pt</code>, <code>.pth</code>) for safe validation
          and automatic architecture analysis.
        </p>
      </div>

      <form
        onSubmit={handleUpload}
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-4"
      >
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setIsDragging(false)
            handleFileSelect(e.dataTransfer.files?.[0])
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
            isDragging
              ? 'border-indigo-400 bg-indigo-500/10'
              : 'border-slate-700 bg-slate-950/40 hover:border-slate-500'
          }`}
        >
          <UploadCloud className="h-9 w-9 text-indigo-400" />
          <p className="mt-3 text-sm font-medium text-slate-200">
            {selectedFile
              ? `${selectedFile.name} (${formatBytes(selectedFile.size)})`
              : 'Drag and drop a PyTorch model file here, or click to browse'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supported: TorchScript (.pt, .pth) or weights_only state_dict (.pt, .pth) · Max 500 MB
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pt,.pth"
            className="hidden"
            onChange={(e) => handleFileSelect(e.target.files?.[0])}
          />
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-slate-400">
              Model Name (optional)
            </label>
            <input
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder="e.g., ResNet18 CIFAR10"
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400">
              Architecture (required for state_dict files)
            </label>
            <select
              value={architecture}
              onChange={(e) => setArchitecture(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Auto-detect (TorchScript / raw state_dict)</option>
              {architectures.map((arch) => (
                <option key={arch.key} value={arch.key}>
                  {arch.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {uploading && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-slate-400">
              <span>Uploading & analyzing model...</span>
              <span>{progress}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-indigo-500 transition-all"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        {successMsg && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {successMsg}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={uploading || !selectedFile}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <FileUp className="h-4 w-4" />
            {uploading ? 'Uploading...' : 'Upload & Analyze'}
          </button>
        </div>
      </form>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <h3 className="text-sm font-semibold text-white">Uploaded Models ({models.length})</h3>
        </div>

        {models.length === 0 ? (
          <div className="px-5 py-10 text-center text-sm text-slate-400">
            No models uploaded yet. Upload a <code>.pt</code> or <code>.pth</code> file above to
            begin.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-5 py-3">Name</th>
                  <th className="px-5 py-3">Architecture</th>
                  <th className="px-5 py-3">Parameters</th>
                  <th className="px-5 py-3">Layers</th>
                  <th className="px-5 py-3">File Size</th>
                  <th className="px-5 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {models.map((m) => (
                  <tr key={m.id} className="hover:bg-slate-800/40">
                    <td className="px-5 py-3">
                      <div className="font-medium text-white">{m.name}</div>
                      <div className="text-xs text-slate-500">{m.filename}</div>
                    </td>
                    <td className="px-5 py-3 text-slate-300">{m.architecture || '—'}</td>
                    <td className="px-5 py-3 text-slate-300">
                      {m.total_params != null ? m.total_params.toLocaleString() : '—'}
                    </td>
                    <td className="px-5 py-3 text-slate-300">{m.num_layers ?? '—'}</td>
                    <td className="px-5 py-3 text-slate-300">{formatBytes(m.file_size_bytes)}</td>
                    <td className="px-5 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onInspectModel(m.id)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20"
                        >
                          <Cpu className="h-3.5 w-3.5" />
                          Analyze
                        </button>
                        <button
                          type="button"
                          disabled={deletingId === m.id}
                          onClick={() => handleDelete(m.id, m.name)}
                          className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          Delete
                        </button>
                      </div>
                    </td>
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
