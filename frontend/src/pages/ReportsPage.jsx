import { Download, FileSpreadsheet, FileText } from 'lucide-react'
import {
  getAllExperimentsCsvUrl,
  getExperimentCsvReportUrl,
  getExperimentPdfReportUrl,
} from '../services/api'

export default function ReportsPage({ experiments }) {
  const completed = experiments.filter((e) => e.status === 'completed')

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-white">Reports</h2>
          <p className="mt-1 text-sm text-slate-400">
            Generate and download PDF and CSV optimization reports from recorded experiments.
          </p>
        </div>

        <a
          href={getAllExperimentsCsvUrl()}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700"
        >
          <Download className="h-4 w-4" />
          Export All Experiments (CSV)
        </a>
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
        {completed.length === 0 ? (
          <div className="px-5 py-10 text-center text-sm text-slate-400">
            No completed optimization experiments yet. Run an optimization first to generate
            reports.
          </div>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-5 py-3">Experiment</th>
                <th className="px-5 py-3">Model</th>
                <th className="px-5 py-3">Technique</th>
                <th className="px-5 py-3">Size Reduction</th>
                <th className="px-5 py-3">Completed</th>
                <th className="px-5 py-3 text-right">Downloads</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {completed.map((exp) => (
                <tr key={exp.id} className="hover:bg-slate-800/40">
                  <td className="px-5 py-3 font-mono text-xs text-slate-400">#{exp.id}</td>
                  <td className="px-5 py-3 font-medium text-white">{exp.model_name}</td>
                  <td className="px-5 py-3 text-slate-300">{exp.technique.replace('_', ' ')}</td>
                  <td className="px-5 py-3 text-emerald-400">
                    {exp.size_reduction_pct != null ? `${exp.size_reduction_pct}%` : '—'}
                  </td>
                  <td className="px-5 py-3 text-xs text-slate-400">
                    {exp.completed_at || exp.created_at}
                  </td>
                  <td className="px-5 py-3 text-right">
                    <div className="inline-flex items-center gap-2">
                      <a
                        href={getExperimentPdfReportUrl(exp.id)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20"
                      >
                        <FileText className="h-3.5 w-3.5" />
                        PDF
                      </a>
                      <a
                        href={getExperimentCsvReportUrl(exp.id)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
                      >
                        <FileSpreadsheet className="h-3.5 w-3.5" />
                        CSV
                      </a>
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
