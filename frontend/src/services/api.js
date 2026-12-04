const API_BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  })

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`
    try {
      const payload = await response.json()
      if (payload?.detail) {
        message = payload.detail
      }
    } catch {
      const text = await response.text()
      if (text) message = text
    }
    throw new Error(message)
  }

  return response.json()
}

export function fetchHealth() {
  return request('/health')
}

export function fetchDashboardSummary() {
  return request('/dashboard/summary')
}

export function fetchArchitectures() {
  return request('/models/architectures')
}

export function fetchModels() {
  return request('/models')
}

export function fetchModelDetail(modelId) {
  return request(`/models/${modelId}`)
}

export function reanalyzeModel(modelId, architecture) {
  return request(`/analysis/${modelId}`, {
    method: 'POST',
    body: JSON.stringify({ architecture: architecture || null }),
  })
}

export function deleteModel(modelId) {
  return request(`/models/${modelId}`, { method: 'DELETE' })
}

export function fetchModelProfile(modelId) {
  return request(`/benchmarking/${modelId}`)
}

export function runModelProfile(modelId, payload) {
  return request(`/benchmarking/${modelId}`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function runOptimization(payload) {
  return request('/optimization/run', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function fetchExperiments() {
  return request('/optimization/experiments')
}

export function fetchExperimentDetail(experimentId) {
  return request(`/optimization/experiments/${experimentId}`)
}

export function getOptimizedDownloadUrl(experimentId) {
  return `${API_BASE}/optimization/download/${experimentId}`
}

export function fetchExperimentComparison(experimentId) {
  return request(`/experiments/${experimentId}/compare`)
}

export function deleteExperiment(experimentId) {
  return request(`/experiments/${experimentId}`, { method: 'DELETE' })
}

export function getExperimentCsvReportUrl(experimentId) {
  return `${API_BASE}/reports/${experimentId}/csv`
}

export function getExperimentPdfReportUrl(experimentId) {
  return `${API_BASE}/reports/${experimentId}/pdf`
}

export function getAllExperimentsCsvUrl() {
  return `${API_BASE}/reports/summary/csv`
}

export function fetchSettings() {
  return request('/settings')
}

export function fetchDatasets() {
  return request('/datasets')
}

export async function uploadDataset(file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await fetch(`${API_BASE}/datasets/upload`, {
    method: 'POST',
    body: formData,
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.detail || `Dataset upload failed (${response.status})`)
  }
  return payload
}

export function uploadModel({ file, name, architecture, onProgress }) {
  return new Promise((resolve, reject) => {
    const formData = new FormData()
    formData.append('file', file)
    if (name) formData.append('name', name)
    if (architecture) formData.append('architecture', architecture)

    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/models/upload`)

    xhr.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100))
      }
    })

    xhr.addEventListener('load', () => {
      try {
        const parsed = JSON.parse(xhr.responseText || '{}')
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed)
        } else {
          reject(new Error(parsed.detail || `Upload failed (${xhr.status})`))
        }
      } catch {
        reject(new Error(`Upload failed (${xhr.status})`))
      }
    })

    xhr.addEventListener('error', () => {
      reject(new Error('Network error while uploading model.'))
    })

    xhr.send(formData)
  })
}
