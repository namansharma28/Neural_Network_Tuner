# Neural Network Tuner

An AI/ML framework and web dashboard for analyzing, profiling, optimizing, benchmarking, and comparing trained PyTorch neural network models.

## Implemented Features
- **Model Upload & Safe Management:** Upload `.pt` / `.pth` TorchScript archives or `weights_only=True` state dictionaries paired with supported architectures (`resnet18`, `resnet34`, `resnet50`, `mobilenet_v2`, `efficientnet_b0`, `vgg16`, `shufflenet_v2_x0_5`, `shufflenet_v2_x1_0`, `simple_cnn`, `simple_mlp`), with extension/size validation and path-traversal protection.
- **Model Architecture Analyzer:** Layer-wise breakdown, parameter counts (total, trainable, non-trainable), weight shapes, parameter distribution chart, disk & parameter memory size, and input dimensions.
- **Inference Performance Profiler:** Controlled latency benchmarking (warmup + timed runs, average/median/min/max), throughput (predictions/sec), peak memory usage (CPU/CUDA), and MACs/FLOPs estimation.
- **Optimization Engine:**
  - **Unstructured Pruning:** Global L1, local L1, and random magnitude pruning with sparsity reporting.
  - **Structured Pruning:** L1/L2 channel & neuron pruning with physical Sequential layer compaction.
  - **Quantization:** Dynamic INT8 (`quantize_dynamic`) and Static INT8 PTQ with calibration.
  - **Fine-Tuning:** Configurable epochs, learning rate, batch size, and optimizer (`Adam`/`SGD`) with epoch-wise loss/accuracy tracking.
- **Model Comparison & Experiment History:** Before-vs-after comparison tables, Recharts bar charts, percentage improvements, artifact download, and SQLite-backed experiment history.
- **PDF & CSV Report Generation:** Export single-experiment PDF/CSV reports or a full-history CSV summary.

## Zero-to-Running Setup

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Backend (FastAPI + PyTorch)
```bash
cd neural-network-tuner/backend
python3 -m venv .venv
source .venv/bin/activate

# GPU (CUDA) machine:
pip install -r requirements.txt

# OR CPU-only machine (faster/smaller download):
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

uvicorn app.main:app --reload --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (React + Vite)
```bash
cd neural-network-tuner/frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` to `http://127.0.0.1:8000`.

### 3. Generate Sample Models (Optional)
```bash
cd neural-network-tuner
backend/.venv/bin/python sample_models/generate_samples.py
```

### 4. Run Automated Tests
```bash
cd neural-network-tuner
backend/.venv/bin/pytest -v tests/
```
