# PROJECT CONTEXT — Neural Network Tuner

## 1. Project Overview
**Neural Network Tuner** is an AI/ML framework with an interactive web-based dashboard designed to analyze, optimize, benchmark, and compare already-trained PyTorch neural network models. Its primary objective is to reduce model size, memory footprint, computational cost (FLOPs/MACs where supported), and inference latency while preserving acceptable prediction accuracy.

This is a full-stack engineering system—not a static demo or hardcoded mockup. All metrics, optimizations, and benchmarks are computed by the backend ML engine on real models.

## 2. Repository Inspection & Current Status
- **Repository Root:** `/home/nmn/Projects/minor-project`
- **Project Directory:** `/home/nmn/Projects/minor-project/neural-network-tuner`
- **Initial State:** Only `ABOUT_PROJECT.md` existed; no backend, frontend, tests, or git commits were present yet (`master` branch initialized with 0 commits).
- **Current Phase:** Phase 1 – Foundation.

## 3. Target Architecture
```text
neural-network-tuner/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entrypoint & lifespan
│   │   ├── api/                 # Route handlers (health, models, analysis, optimization, benchmarking, experiments, reports)
│   │   ├── core/                # Config & security utilities
│   │   ├── database/            # SQLite connection, models, and CRUD helpers
│   │   ├── schemas/             # Pydantic request/response models
│   │   ├── services/            # Independent ML services (loader, analyzer, profiler, pruning, quantization, fine-tuning, evaluation, reports)
│   │   └── utils/               # Shared helpers
│   ├── uploads/                 # Original uploaded models (never overwritten)
│   ├── optimized_models/        # Saved optimized artifacts
│   ├── reports/                 # Generated PDF/CSV reports
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/          # Reusable UI components
│   │   ├── layouts/             # Sidebar & shell layout
│   │   ├── pages/               # Dashboard, Models, Analyzer, Profiler, Optimization, Comparison, History, Reports, Settings
│   │   ├── services/            # Backend API client
│   │   ├── hooks/               # Custom React hooks
│   │   ├── utils/               # Formatting & helpers
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
├── sample_models/
├── sample_datasets/
├── docs/
├── tests/
├── .gitignore
├── PROJECT_CONTEXT.md
├── DEVELOPMENT_ROADMAP.md
└── README.md
```

## 4. Core Functional Modules
1. **Model Upload and Management:** Safe validation, storage, and metadata tracking for trained PyTorch models.
2. **Model Architecture Analyzer:** Layer-wise inspection, parameter counts (total/trainable/non-trainable), and disk/memory size calculation.
3. **Performance Profiler:** Inference latency (warmup + timed runs), memory usage, and FLOPs/MACs estimation where supported.
4. **Structured Pruning:** Channel/filter pruning that alters actual tensor/layer dimensions for real size and speed gains.
5. **Unstructured Pruning:** Magnitude-based weight pruning (L1/global) with sparsity reporting (distinguishing sparsity from compressed disk size).
6. **Quantization:** Dynamic / static PTQ workflows supported on CPU-only PyTorch systems.
7. **Fine-Tuning:** Post-optimization recovery training on supported datasets.
8. **Model Evaluation and Comparison:** Identical-condition evaluation comparing original vs. optimized models across accuracy, size, latency, memory, and FLOPs.
9. **Optimization History:** SQLite-backed experiment tracking with configuration, status, and metrics.
10. **Report Generation:** Exportable PDF and CSV optimization reports.

## 5. Technology Stack
- **Frontend:** React.js, Vite, Tailwind CSS, Recharts, Lucide React
- **Backend:** Python 3, FastAPI, Uvicorn, Pydantic
- **ML & Optimization:** PyTorch, Torchvision, NumPy, Pandas, Scikit-learn
- **Database & Storage:** SQLite + local managed directories (`uploads/`, `optimized_models/`, `reports/`)

## 6. Technical & Security Rules
- Never fabricate or hardcode metrics, accuracy, or benchmark results.
- Preserve original uploaded models; always write optimized outputs separately.
- Distinguish pruning sparsity from actual model-size or latency reduction.
- Keep all ML algorithms usable on CPU-only systems and decoupled from FastAPI route handlers.
- Validate uploaded files, restrict upload sizes, prevent path traversal, and keep file access within managed directories.
