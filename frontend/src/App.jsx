import { useCallback, useEffect, useState } from 'react'
import DashboardLayout from './layouts/DashboardLayout'
import DashboardPage from './pages/DashboardPage'
import PlaceholderPage from './pages/PlaceholderPage'
import { fetchDashboardSummary, fetchHealth } from './services/api'

const PAGE_META = {
  models: {
    title: 'Models',
    phase: 'Phase 2',
    description: 'Upload, validate, and manage trained PyTorch neural network models.',
  },
  analyzer: {
    title: 'Model Analyzer',
    phase: 'Phase 2',
    description: 'Inspect layer-wise architecture, parameter counts, and model size.',
  },
  profiler: {
    title: 'Performance Profiler',
    phase: 'Phase 3',
    description: 'Measure inference latency, memory consumption, and FLOPs/MACs.',
  },
  optimization: {
    title: 'Optimization',
    phase: 'Phase 4',
    description: 'Configure and run structured pruning, unstructured pruning, quantization, and fine-tuning.',
  },
  comparison: {
    title: 'Model Comparison',
    phase: 'Phase 5',
    description: 'Compare original vs. optimized models across accuracy, size, and latency.',
  },
  history: {
    title: 'Experiment History',
    phase: 'Phase 5',
    description: 'Review past optimization runs, parameters, and outcomes.',
  },
  reports: {
    title: 'Reports',
    phase: 'Phase 6',
    description: 'Generate and download PDF and CSV optimization reports.',
  },
  settings: {
    title: 'Settings',
    phase: 'Phase 6',
    description: 'Configure backend limits, profiling defaults, and storage paths.',
  },
}

export default function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(null)
  const [summary, setSummary] = useState(null)
  const [loading, setLoading] = useState(false)
  const [summaryError, setSummaryError] = useState(null)

  const loadData = useCallback(async () => {
    setLoading(true)
    setHealthError(null)
    setSummaryError(null)

    try {
      const [healthData, summaryData] = await Promise.all([
        fetchHealth(),
        fetchDashboardSummary(),
      ])
      setHealth(healthData)
      setSummary(summaryData)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unknown error'
      setHealthError(message)
      setSummaryError(message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadData()
  }, [loadData])

  const meta = PAGE_META[activePage]

  return (
    <DashboardLayout
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthError={healthError}
    >
      {activePage === 'dashboard' ? (
        <DashboardPage
          summary={summary}
          loading={loading}
          error={summaryError}
          onRefresh={loadData}
        />
      ) : (
        <PlaceholderPage
          title={meta.title}
          phase={meta.phase}
          description={meta.description}
        />
      )}
    </DashboardLayout>
  )
}
