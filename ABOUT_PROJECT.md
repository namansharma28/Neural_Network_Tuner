# MASTER PROJECT PROMPT
# NEURAL NETWORK TUNER
### AI/ML Framework for Neural Network Model Analysis and Optimization

You are working as the lead AI/ML engineer, software architect, and full-stack developer for our college Minor Project.

Your responsibility is to understand the complete project, design its architecture, implement its features, and gradually build a fully functional application. Do not treat this as a simple college demo or static website. Build a technically meaningful, modular, extensible, and working software system.

You must understand the project context below before making any implementation decisions.

---

# 1. PROJECT IDENTITY

**Project Name:** Neural Network Tuner

**Project Domain:** Artificial Intelligence, Machine Learning, Deep Learning, Model Optimization

**Project Type:** AI/ML-based software framework with a web-based user interface.

**Primary Objective:**

Neural Network Tuner is an AI/ML framework designed to analyze and improve the efficiency of trained neural network models.

The framework will provide tools to inspect neural network architecture, model parameters, computational cost, memory consumption, model size, and inference latency.

It will implement model optimization techniques such as:

1. Structured Pruning
2. Unstructured Pruning
3. Quantization
4. Fine-Tuning

The system will benchmark and compare the original and optimized models using:

- Model Accuracy
- Model Size
- Inference Latency
- Memory Consumption
- Computational Requirements (FLOPs/MACs, where supported)

The main objective is to reduce the computational requirements and resource consumption of neural networks while maintaining acceptable prediction accuracy.

**Important:** This project is not intended to train large AI models from scratch. Its primary focus is to analyze, optimize, and benchmark already-trained neural network models.

---

# 2. WHAT WE ARE BUILDING

We want to build a working software application called Neural Network Tuner.

The application should have two major components:

### A. Backend – Neural Network Optimization Engine

This is the core of the project.

It should:
- Accept trained neural network models.
- Load and inspect model architectures.
- Extract model parameters and layer information.
- Calculate model size and computational statistics.
- Measure inference latency.
- Apply optimization techniques.
- Evaluate optimized models.
- Compare original and optimized models.
- Generate reports and visualizations.

### B. Frontend – Interactive Web Dashboard

This is the interface through which users interact with the framework.

Users should be able to:
- Upload their trained model.
- View model architecture and statistics.
- Select optimization techniques.
- Configure optimization parameters.
- Execute optimization.
- Monitor optimization progress.
- View before-and-after performance comparisons.
- Download optimized models.
- Export optimization reports.

The frontend must communicate with the actual backend. Do not create fake buttons, hardcoded results, or non-functional dashboard components.

---

# 3. RECOMMENDED TECHNOLOGY STACK

Use the following technology stack unless there is a strong technical reason to change something.

### Frontend
- React.js
- Vite
- Tailwind CSS
- Recharts for charts
- Lucide React for icons

### Backend
- Python
- FastAPI
- Uvicorn
- Pydantic

### Machine Learning
- PyTorch as the primary ML framework.
- Torchvision for supported pretrained models and datasets.
- NumPy
- Pandas
- Scikit-learn where required.
- PyTorch Profiler or appropriate profiling tools for performance analysis.

### Model Optimization
- PyTorch pruning utilities.
- Quantization using supported PyTorch quantization workflows.
- Fine-tuning using PyTorch training utilities.

### Data Storage
- SQLite initially for storing optimization history and metadata.
- Local filesystem for uploaded models, optimized models, and generated reports.

### Visualization
- Recharts for frontend graphs.
- Matplotlib where backend-generated visualizations are necessary.

### Development Tools
- Git and GitHub.
- VS Code or another compatible IDE.
- Python virtual environment.

Keep the project easy to run locally on a normal development machine. GPU support should be optional, not mandatory.

---

# 4. CORE FUNCTIONAL MODULES

Implement the following modules as separate, maintainable components.

## MODULE 1: Model Upload and Management

Users should be able to upload pretrained neural network models.

Initially support:
- PyTorch `.pth`
- PyTorch `.pt`
- PyTorch state dictionaries when the corresponding model architecture is available.

Requirements:
- Validate file extensions and file sizes.
- Store uploaded models securely.
- Generate a unique model identifier.
- Maintain model metadata.
- Handle invalid and unsupported models gracefully.
- Provide an option to remove uploaded models.

Important security requirement:

Never blindly load untrusted Python pickle-based model files. Prefer safer loading mechanisms such as `weights_only=True` where supported, and require an explicit trusted architecture or model definition for state dictionaries. Do not execute arbitrary uploaded code.

## MODULE 2: Model Architecture Analyzer

After uploading a model, analyze it automatically.

Extract and display:

- Model name.
- Architecture.
- Total parameters.
- Trainable parameters.
- Non-trainable parameters.
- Number of layers/modules.
- Layer-wise information.
- Weight shapes.
- Parameter distribution.
- Estimated model storage size.
- Supported input dimensions.

Provide a visual representation of the model architecture wherever possible.

The analyzer should work with supported PyTorch models and clearly explain when a model cannot be analyzed.

## MODULE 3: Performance Profiler

Analyze the computational and runtime characteristics of the original model.

Calculate or measure:

1. Total parameters.
2. Model storage size.
3. Estimated FLOPs/MACs where supported.
4. Inference latency.
5. Peak memory usage where measurable.
6. Throughput (predictions per second).

Benchmarking rules:

- Use a consistent input shape.
- Perform warm-up iterations.
- Measure multiple inference runs.
- Report average and preferably median latency.
- Use appropriate synchronization when benchmarking CUDA.
- Clearly distinguish CPU and GPU results.
- Report hardware and benchmark configuration.

Do not confuse parameter count with model size or FLOPs with inference latency.

## MODULE 4: Structured Pruning

Implement structured pruning.

Structured pruning removes entire filters, channels, neurons, or other supported structural units from a model.

Expected workflow:

1. Load the original model.
2. Identify eligible layers.
3. Calculate pruning importance.
4. Allow the user to specify pruning percentage.
5. Apply structured pruning.
6. Produce a compact model where physically removing dimensions is supported.
7. Evaluate the optimized model.
8. Compare it against the original.

Important:

Using PyTorch pruning masks alone does not necessarily reduce the actual model dimensions or inference time. Implement real structural reconstruction where supported, or clearly distinguish masked pruning from physically compacted pruning.

## MODULE 5: Unstructured Pruning

Implement unstructured pruning.

This technique removes individual low-importance weights rather than entire channels or filters.

Allow users to configure:

- Pruning percentage.
- Pruning method.
- Eligible layers.

Possible importance methods:
- L1 norm.
- L2 norm.
- Global magnitude-based pruning.

Show:
- Original nonzero parameters.
- Remaining nonzero parameters.
- Sparsity percentage.
- Model size comparison.
- Accuracy difference.

Do not claim that sparse weights automatically reduce dense-model inference latency. Explain the difference between sparsity and actual hardware acceleration.

## MODULE 6: Quantization

Implement model quantization to reduce numerical precision and potentially decrease model size and inference cost.

Initially investigate and support:

- Dynamic quantization where supported.
- Static quantization where supported.
- INT8 quantization where supported.

Allow users to choose available precision options.

Display:
- Original precision.
- Optimized precision.
- Original model size.
- Quantized model size.
- Accuracy before and after quantization.
- Inference latency before and after quantization.

Important:

Quantization support varies by model architecture, operator, backend, and hardware. Do not show an optimization as successful if the underlying operation was not actually performed.

## MODULE 7: Fine-Tuning

Fine-tune optimized models to recover accuracy lost during pruning or quantization.

Provide:
- Dataset selection or upload.
- Training and validation dataset configuration.
- Number of epochs.
- Learning rate.
- Batch size.
- Optimizer selection.
- Loss function selection where appropriate.

Display:
- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Epoch-wise progress.

The framework must not silently train on fabricated data.

Provide a small, clearly labelled demonstration dataset or sample workflow for testing. Users should also be able to supply compatible datasets.

## MODULE 8: Model Evaluation and Comparison

This is one of the most important modules.

Every optimization should be compared against the original model.

Create a comparison containing:

| Metric | Original Model | Optimized Model |
|---|---|---|
| Accuracy | Actual value | Actual value |
| Model Size | Actual value | Actual value |
| Parameters | Actual value | Actual value |
| Nonzero Parameters | Actual value | Actual value |
| Inference Latency | Actual value | Actual value |
| Memory Usage | Actual value | Actual value |
| FLOPs/MACs | Actual value | Actual value |

Calculate:

- Accuracy change.
- Model size reduction percentage.
- Parameter reduction percentage.
- Latency improvement percentage.
- Memory reduction percentage.

Use actual measured results.

If a metric is unavailable, display N/A instead of inventing a value.

## MODULE 9: Optimization History

Store previous optimization experiments.

Each experiment should include:
- Experiment ID.
- Original model ID.
- Optimization technique.
- Configuration.
- Execution date.
- Original metrics.
- Optimized metrics.
- Optimization status.
- Output model location.

Users should be able to view previous experiments and compare their results.

## MODULE 10: Report Generation

Generate downloadable optimization reports.

The report should contain:

1. Project/application name.
2. Original model information.
3. Architecture analysis.
4. Original performance metrics.
5. Optimization technique.
6. Optimization configuration.
7. Optimized model metrics.
8. Before-and-after comparison.
9. Graphs and performance analysis.
10. Conclusion.

Support PDF and CSV export initially.

---

# 5. APPLICATION USER INTERFACE

Build a modern, professional dashboard.

The design should look like a real AI/ML developer tool, not a basic college project website.

### Main Dashboard

Show:
- Total uploaded models.
- Total optimization experiments.
- Successfully optimized models.
- Average model size reduction.
- Recent experiments.

### Sidebar Navigation

Include:

1. Dashboard
2. Models
3. Model Analyzer
4. Performance Profiler
5. Optimization
6. Model Comparison
7. Experiment History
8. Reports
9. Settings

### Model Upload Page

Include:
- Drag-and-drop upload.
- File selection.
- Supported file formats.
- Upload progress.
- Model validation status.

### Model Analysis Page

Include:
- Model overview.
- Architecture details.
- Parameter statistics.
- Layer-wise information.
- Model visualization.

### Optimization Page

Allow the user to select:

- Structured Pruning
- Unstructured Pruning
- Quantization
- Fine-Tuning

Show configuration options based on the selected technique.

Add a button to start optimization.

### Comparison Page

Show original versus optimized results through:

- Comparison tables.
- Bar charts.
- Metric cards.
- Percentage improvement indicators.

### History Page

Display all previous experiments with their statuses and configurations.

### Reports Page

Allow users to generate and download reports.

---

# 6. SYSTEM WORKFLOW

The complete application should follow this workflow:

STEP 1: User opens the Neural Network Tuner dashboard.

STEP 2: User uploads an already-trained neural network model.

STEP 3: Backend validates and loads the supported model.

STEP 4: Model Analyzer extracts architecture and parameter information.

STEP 5: Performance Profiler benchmarks the original model.

STEP 6: User selects an optimization technique.

STEP 7: User configures optimization parameters.

STEP 8: Backend applies the selected optimization.

STEP 9: Fine-tuning can optionally be performed.

STEP 10: The optimized model is evaluated using the same evaluation setup as the original model.

STEP 11: The system compares original and optimized metrics.

STEP 12: Results are displayed on the frontend.

STEP 13: User downloads the optimized model and performance report.

STEP 14: Experiment details are saved in optimization history.

The complete workflow must use actual backend operations.

---

# 7. FUTURE DEVELOPMENT SCOPE

The project should be designed so that future features can be added without rewriting the entire application.

These are planned future extensions, not necessarily mandatory features for the first working version.

## Future Phase 1: Advanced Model Support

- ONNX model support.
- TensorFlow/Keras model support.
- Transformer model optimization.
- NLP model optimization.
- Computer vision model optimization.
- Large Language Model optimization.

## Future Phase 2: Advanced Optimization

- Knowledge distillation.
- Mixed precision.
- Automatic optimization strategy selection.
- Hardware-aware optimization.
- Layer-wise optimization.
- Neural architecture search integration.

## Future Phase 3: Automated Optimization Recommendation

Develop an intelligent recommendation engine.

It should analyze:
- Model architecture.
- Parameter count.
- Memory consumption.
- Accuracy.
- Inference latency.
- Available hardware.

Based on this information, recommend suitable optimization techniques.

For example:

If a model is excessively large, recommend pruning or quantization.

If inference latency is high, investigate computationally expensive layers and recommend appropriate optimizations.

If accuracy drops significantly after pruning, recommend fine-tuning.

The recommendation engine must be based on actual model characteristics and documented rules initially. It does not need to be a separate trained AI model in the first version.

## Future Phase 4: Hardware-Aware Optimization

- CPU optimization.
- GPU optimization.
- Edge-device optimization.
- Mobile deployment.
- Raspberry Pi deployment.
- Hardware-specific benchmarking.

## Future Phase 5: Cloud-Based Platform

- Cloud model storage.
- Remote optimization.
- GPU-based optimization.
- Multi-user accounts.
- Experiment sharing.
- Team collaboration.

## Future Phase 6: Advanced Analytics

- Optimization history analytics.
- Automated experiment comparison.
- Accuracy versus efficiency trade-off visualization.
- Pareto frontier analysis.
- Optimization recommendation based on previous experiments.

---

# 8. SOFTWARE ARCHITECTURE AND CODE QUALITY

Follow a modular architecture.

Recommended structure:

neural-network-tuner/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── models.py
│   │   │   ├── analysis.py
│   │   │   ├── optimization.py
│   │   │   ├── benchmarking.py
│   │   │   ├── experiments.py
│   │   │   └── reports.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── security.py
│   │   ├── services/
│   │   │   ├── model_loader.py
│   │   │   ├── model_analyzer.py
│   │   │   ├── profiler.py
│   │   │   ├── pruning.py
│   │   │   ├── quantization.py
│   │   │   ├── fine_tuning.py
│   │   │   ├── evaluation.py
│   │   │   └── report_generator.py
│   │   ├── database/
│   │   ├── schemas/
│   │   └── utils/
│   ├── uploads/
│   ├── optimized_models/
│   ├── reports/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── layouts/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── utils/
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
│
├── sample_models/
├── sample_datasets/
├── docs/
├── tests/
├── .gitignore
└── README.md

You can improve this structure if required, but maintain separation between API routes, ML logic, database operations, and frontend components.

Code quality requirements:

- Use reusable components.
- Follow clean coding practices.
- Add type hints to Python functions.
- Handle errors properly.
- Validate user inputs.
- Write meaningful comments where necessary.
- Keep optimization algorithms independent of API endpoints.
- Write unit tests for core ML operations.
- Avoid unnecessary dependencies.
- Maintain clear documentation.

---

# 9. IMPORTANT TECHNICAL RULES

These rules must be followed throughout development.

1. Do not generate fake model metrics.
2. Do not hardcode optimization results.
3. Do not use random numbers to simulate accuracy or performance.
4. Do not create frontend-only optimization functionality.
5. Do not claim that an optimization was successful unless the actual backend operation completed.
6. Preserve the original uploaded model.
7. Save optimized models separately.
8. Use identical evaluation conditions for original and optimized models.
9. Handle unsupported model architectures gracefully.
10. Do not claim universal compatibility with every PyTorch model.
11. Do not confuse pruning sparsity with actual model-size or latency reduction.
12. Do not confuse theoretical FLOPs reduction with measured speed improvement.
13. Display proper error messages when an operation fails.
14. Show loading states during long-running operations.
15. Keep the application usable on CPU-only systems.
16. Make optimization operations asynchronous or background-task-based when necessary.
17. Never overwrite the original model.
18. Never fabricate dataset results or benchmark results.

Security:
- Validate uploaded files.
- Restrict upload sizes.
- Use safe model-loading practices.
- Prevent path traversal.
- Keep file access restricted to application-managed directories.
- Do not expose arbitrary server file paths to users.

---

# 10. DEVELOPMENT STRATEGY

Do not attempt to implement every feature in one huge operation.

Develop the application incrementally in the following order.

### PHASE 1 – Foundation

- Inspect the existing project directory.
- Understand existing code before modifying it.
- Initialize frontend and backend.
- Configure FastAPI.
- Configure React.
- Establish frontend-backend communication.
- Set up SQLite.
- Create the basic dashboard.
- Create project documentation.

### PHASE 2 – Model Management and Analysis

- Implement model upload.
- Implement model validation.
- Implement safe model loading.
- Implement architecture analysis.
- Extract parameter information.
- Calculate model size.
- Display model statistics on the frontend.

### PHASE 3 – Performance Profiling

- Implement inference benchmarking.
- Measure latency.
- Measure memory usage where possible.
- Estimate FLOPs where supported.
- Display original model performance.

### PHASE 4 – Optimization Engine

Implement in this order:

1. Unstructured pruning.
2. Structured pruning.
3. Quantization.
4. Fine-tuning.

Test every technique independently before integrating it into the frontend.

### PHASE 5 – Comparison and History

- Evaluate optimized models.
- Compare original and optimized metrics.
- Save experiments.
- Display optimization history.
- Generate charts.

### PHASE 6 – Reports and Finalization

- Generate PDF reports.
- Add CSV exports.
- Improve UI/UX.
- Add error handling.
- Add automated tests.
- Write README documentation.
- Test the complete workflow.

---

# 11. EXPECTED FINAL PRODUCT

The final product must be a working application where a user can:

1. Open a professional web dashboard.
2. Upload a compatible pretrained PyTorch model.
3. Inspect the model architecture.
4. View parameter and model-size statistics.
5. Benchmark the original model.
6. Select an optimization technique.
7. Configure the optimization.
8. Run actual model optimization.
9. Evaluate the optimized model.
10. Compare original and optimized performance.
11. Download the optimized model.
12. View experiment history.
13. Generate a performance report.

This is the minimum target for a meaningful working version.

The system must demonstrate the central research objective of the project: improving neural network efficiency while measuring the trade-off between resource consumption and model accuracy.

---

# 12. YOUR RESPONSIBILITIES AS THE IDE AI AGENT

You are expected to work independently as an experienced development agent.

Follow these instructions:

**A. Understand Before Coding**

First inspect the entire existing repository. Identify existing code, dependencies, configuration, and incomplete implementations.

Do not delete or overwrite working code without a valid reason.

**B. Plan the Implementation**

Create a development roadmap and identify dependencies between modules.

**C. Build Real Functionality**

Prioritize functional ML algorithms and backend integration over visual appearance.

**D. Work Incrementally**

Complete one module, test it, and then move to the next.

**E. Maintain Project Context**

Treat all requirements in this prompt as the project's permanent technical specification. Do not repeatedly ask the user to explain the project.

**F. Make Sensible Decisions**

When a minor implementation decision is unclear, select a sensible industry-standard approach and continue.

Ask questions only when a decision materially affects the project's requirements or cannot reasonably be inferred.

**G. Report Progress**

After every major implementation stage, explain:
- What was implemented.
- Which files were created or modified.
- What works currently.
- What remains incomplete.
- How to run and test the application.

**H. Fix Errors**

If code fails, investigate and fix the actual issue rather than hiding it with workarounds.

**I. Maintain Documentation**

Keep README.md updated with installation, setup, execution, API usage, and supported features.

**J. Never Pretend**

If a feature is not implemented, clearly state that it is pending. Never report successful execution without verifying it.

---

# 13. FIRST TASK – START WORKING NOW

Before implementing anything, perform the following tasks:

1. Inspect the existing repository and its directory structure.
2. Identify whether frontend, backend, or other project files already exist.
3. Identify the current implementation status.
4. Compare the existing project against this specification.
5. Identify missing components and technical issues.
6. Create a `PROJECT_CONTEXT.md` file containing the project's objectives, architecture, modules, technology stack, development phases, and implementation status.
7. Create a `DEVELOPMENT_ROADMAP.md` file with a practical implementation checklist.

Then start implementing Phase 1.

Do not just provide a theoretical explanation or code snippets. Actually create and modify project files in the working directory, execute necessary commands, and verify that the implementation works.

If the environment cannot execute a particular command, clearly explain the limitation and provide the next actionable step.

**FINAL INSTRUCTION:**

Your goal is to help us develop Neural Network Tuner into a complete, functional, technically sound AI/ML optimization framework that we can demonstrate, explain, test, and defend during our college Minor Project evaluation.

Always prioritize actual working functionality, measurable optimization results, clean architecture, and extensibility over unnecessary complexity or superficial UI features.

Start by inspecting the repository and then begin development.

# 14. GIT VERSION CONTROL AND COMMIT MANAGEMENT

You must follow a disciplined Git workflow throughout the development of Neural Network Tuner.

The objective is to maintain a clean, modular, traceable, and professionally managed codebase.

### A. Commit After Every Complete Feature or Development Batch

Do not wait until the entire project is finished to make commits.

Whenever you complete a logically independent feature or a meaningful batch of related development work, create a Git commit.

Examples:

- Initial project setup and folder structure.
- Backend initialization and FastAPI configuration.
- Frontend initialization and dashboard setup.
- Database configuration and integration.
- Model upload functionality.
- Model validation and safe loading.
- Model architecture analyzer.
- Performance profiling.
- Unstructured pruning implementation.
- Structured pruning implementation.
- Quantization implementation.
- Fine-tuning implementation.
- Model comparison functionality.
- Experiment history.
- Report generation.
- Testing and bug fixes.
- Documentation updates.

### B. Commit Quality Standards

Every commit must:

1. Represent one logically complete feature or related development batch.
2. Contain only relevant changes.
3. Have a clear and descriptive commit message.
4. Avoid unrelated modifications.
5. Keep the project in a reasonably stable state.
6. Include necessary tests or documentation associated with the feature.

Use conventional commit message formatting wherever appropriate.

Examples:

- `chore: initialize project structure`
- `feat: implement FastAPI backend`
- `feat: add pretrained model upload`
- `feat: implement model architecture analyzer`
- `feat: add inference performance profiler`
- `feat: implement unstructured pruning`
- `feat: implement model quantization`
- `feat: add model comparison dashboard`
- `fix: resolve model loading validation error`
- `test: add pruning module unit tests`
- `docs: update project setup instructions`

### C. Development and Commit Workflow

Follow this sequence for every feature:

1. Understand the feature requirements.
2. Identify the files and modules that need modification.
3. Implement the feature using modular and maintainable code.
4. Test the feature independently.
5. Verify that existing functionality has not been broken.
6. Review the changed files and remove unnecessary modifications.
7. Stage only the relevant files.
8. Create a descriptive Git commit.
9. Update the development roadmap and implementation status.
10. Move to the next feature.

### D. Git Branch Management

- Use `main` as the stable branch.
- Prefer separate feature branches for substantial independent modules.
- Use descriptive branch names such as `feature/model-analyzer`, `feature/pruning-engine`, and `feature/quantization`.
- Merge completed and tested features into `main` when appropriate.
- Avoid committing incomplete experimental code to the stable branch.

For small changes, a separate branch is not mandatory.

### E. Important Restrictions

- Never create meaningless commits just to increase commit count.
- Never combine several unrelated features into one large commit.
- Never commit generated model files, large datasets, temporary files, virtual environments, API secrets, or other unnecessary artifacts.
- Maintain an appropriate `.gitignore`.
- Never rewrite existing Git history, force-push, reset, or discard user changes without explicit permission.
- Before making commits, inspect the repository's Git status.
- Never assume that a commit succeeded without verifying it.
- If Git is not initialized, initialize it only after checking that existing files and history are preserved.
- If a Git operation fails, investigate and report the issue rather than silently skipping it.

### F. Final Git Repository Quality

By the end of development, the repository should contain:

- A clean and understandable commit history.
- Feature-oriented commits.
- Modular and maintainable source code.
- A stable main branch.
- Proper `.gitignore`.
- Updated README and project documentation.
- A traceable development history showing how the application evolved.

**Final Rule:** Treat every completed feature or meaningful development batch as an independent unit of work. Implement, test, review, and commit it before moving to the next major feature whenever practical.

Your goal is not simply to produce working software, but also to maintain a professional development workflow with high-quality, meaningful, and modular Git commits.