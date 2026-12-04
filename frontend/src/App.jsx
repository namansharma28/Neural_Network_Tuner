import { useCallback, useEffect, useState } from 'react'
import DashboardLayout from './layouts/DashboardLayout'
import AnalyzerPage from './pages/AnalyzerPage'
import ComparisonPage from './pages/ComparisonPage'
import DashboardPage from './pages/DashboardPage'
import HistoryPage from './pages/HistoryPage'
import ModelsPage from './pages/ModelsPage'
import OptimizationPage from './pages/OptimizationPage'
import ProfilerPage from './pages/ProfilerPage'
import ReportsPage from './pages/ReportsPage'
import SettingsPage from './pages/SettingsPage'
import {
  fetchArchitectures,
  fetchDashboardSummary,
  fetchExperiments,
  fetchHealth,
  fetchModels,
} from './services/api'

export default function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(null)
  const [summary, setSummary] = useState(null)
  const [models, setModels] = useState([])
  const [experiments, setExperiments] = useState([])
  const [architectures, setArchitectures] = useState([])
  const [selectedModelId, setSelectedModelId] = useState(null)
  const [selectedExperimentId, setSelectedExperimentId] = useState(null)
  const [loading, setLoading] = useState(false)
  const [summaryError, setSummaryError] = useState(null)

  const loadData = useCallback(async () => {
    setLoading(true)
    setHealthError(null)
    setSummaryError(null)

    try {
      const [healthData, summaryData, modelList, archList, expList] = await Promise.all([
        fetchHealth(),
        fetchDashboardSummary(),
        fetchModels(),
        fetchArchitectures(),
        fetchExperiments(),
      ])
      setHealth(healthData)
      setSummary(summaryData)
      setModels(modelList)
      setArchitectures(archList)
      setExperiments(expList)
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

  const handleInspectModel = (modelId) => {
    setSelectedModelId(modelId)
    setActivePage('analyzer')
  }

  const renderPage = () => {
    if (activePage === 'dashboard') {
      return (
        <DashboardPage
          summary={summary}
          loading={loading}
          error={summaryError}
          onRefresh={loadData}
        />
      )
    }
    if (activePage === 'models') {
      return (
        <ModelsPage
          models={models}
          architectures={architectures}
          onModelsChanged={loadData}
          onInspectModel={handleInspectModel}
        />
      )
    }
    if (activePage === 'analyzer') {
      return (
        <AnalyzerPage
          models={models}
          architectures={architectures}
          selectedModelId={selectedModelId}
          onSelectModel={setSelectedModelId}
          onModelsChanged={loadData}
        />
      )
    }
    if (activePage === 'profiler') {
      return (
        <ProfilerPage
          models={models}
          architectures={architectures}
          selectedModelId={selectedModelId}
          onSelectModel={setSelectedModelId}
        />
      )
    }
    if (activePage === 'optimization') {
      return (
        <OptimizationPage
          models={models}
          experiments={experiments}
          selectedModelId={selectedModelId}
          onSelectModel={setSelectedModelId}
          onOptimizationCompleted={loadData}
        />
      )
    }
    if (activePage === 'comparison') {
      return (
        <ComparisonPage
          experiments={experiments}
          selectedExperimentId={selectedExperimentId}
          onSelectExperiment={setSelectedExperimentId}
        />
      )
    }
    if (activePage === 'history') {
      return (
        <HistoryPage
          experiments={experiments}
          onViewComparison={(expId) => {
            setSelectedExperimentId(expId)
            setActivePage('comparison')
          }}
          onExperimentsChanged={loadData}
        />
      )
    }
    if (activePage === 'reports') {
      return <ReportsPage experiments={experiments} />
    }
    return <SettingsPage />
  }

  return (
    <DashboardLayout
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthError={healthError}
    >
      {renderPage()}
    </DashboardLayout>
  )
}
