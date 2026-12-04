# Neural Network Tuner

An AI/ML framework and web dashboard for analyzing, optimizing, benchmarking, and comparing trained PyTorch neural network models.

## Current Status
**Phase 1 – Foundation** (Completed)
- Modular FastAPI backend (`backend/`) with SQLite database initialization and `/api/health`, `/api/dashboard/summary` endpoints.
- React + Vite + Tailwind CSS dashboard (`frontend/`) with 9-section sidebar navigation and live backend connectivity.
- Unit tests (`tests/test_foundation.py`) and project documentation (`PROJECT_CONTEXT.md`, `DEVELOPMENT_ROADMAP.md`).

> Modules for Model Upload & Analysis (Phase 2), Performance Profiling (Phase 3), Optimization Engine (Phase 4), Comparison & History (Phase 5), and Reports (Phase 6) are pending.

## Prerequisites
- Python 3.10+
- Node.js 18+ and npm

## Running Locally

### 1. Backend (FastAPI)
```bash
cd neural-network-tuner/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Frontend (React + Vite)
```bash
cd neural-network-tuner/frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Tests
```bash
cd neural-network-tuner
backend/.venv/bin/pytest -v tests/
```
