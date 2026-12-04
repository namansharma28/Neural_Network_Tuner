import { useEffect, useState } from 'react'
import { Cpu, HardDrive, Settings, ShieldCheck } from 'lucide-react'
import { fetchSettings } from '../services/api'

export default function SettingsPage() {
  const [info, setInfo] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetchSettings()
      .then(setInfo)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load settings.'))
  }, [])

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-white">Settings</h2>
        <p className="mt-1 text-sm text-slate-400">
          Runtime configuration, PyTorch hardware capabilities, and supported architectures.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {!info ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-400">
          Loading runtime configuration...
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Application</span>
                <Settings className="h-4 w-4 text-indigo-400" />
              </div>
              <div className="mt-2 text-lg font-semibold text-white">{info.app_name}</div>
              <p className="mt-1 text-xs text-slate-500">Version {info.app_version}</p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>PyTorch Runtime</span>
                <Cpu className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 text-lg font-semibold text-white">
                PyTorch {info.torch_version}
              </div>
              <p className="mt-1 text-xs text-slate-500">
                {info.cuda_available
                  ? `CUDA GPU: ${info.cuda_device_name}`
                  : 'CPU-only execution mode'}
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Upload Security Policy</span>
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 text-lg font-semibold text-white">
                Max {info.max_upload_size_mb} MB
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Extensions: {info.allowed_extensions.join(', ')} · Safe weights_only / TorchScript
              </p>
            </div>
          </div>

          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <HardDrive className="h-4 w-4 text-indigo-400" />
              Supported State-Dict Architectures ({info.supported_architectures.length})
            </div>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {info.supported_architectures.map((arch) => (
                <div
                  key={arch.key}
                  className="rounded-lg border border-slate-800 bg-slate-950/60 p-3"
                >
                  <div className="text-sm font-medium text-white">{arch.label}</div>
                  <div className="mt-1 font-mono text-xs text-slate-400">
                    key: {arch.key} · input: [{arch.input_shape.join(', ')}]
                  </div>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  )
}
