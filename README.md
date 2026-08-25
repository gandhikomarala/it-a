# Enterprise-Grade Customer Churn Prediction & MLOps Platform

A production-style, modular, high-scale Customer Churn Prediction and MLOps Platform architected with Python, FastAPI, React, TypeScript, Scikit-learn, LightGBM, SHAP, PostgreSQL, Redis, Celery, Docker, and AWS.

## Core Capabilities
- **Automated Data Ingestion & Validation**: Multi-format parsing (CSV, Parquet, JSON), schema inspection, outlier detection, data quality scoring.
- **Advanced Feature Engineering**: Domain-driven behavioral features (tenure dynamics, usage decay, support velocity, payment risk score, engagement index).
- **Multi-Model Machine Learning Engine**: Logistic Regression, Random Forest, Gradient Boosting, LightGBM, Calibrated Ensembles.
- **Explainable AI (XAI)**: SHAP-powered local factor attribution and global feature importance.
- **Enterprise Model Registry & Deployment**: Immutable model versioning, artifact hashing, stage promotion, and zero-downtime rollback.
- **Real-time & High-Throughput Batch Inference**: Sub-20ms single prediction API, streaming chunked batch processing via Celery.
- **Statistical Data & Prediction Drift Monitoring**: Continuous PSI, KS-test, Chi-square test, and automated drift alerting.
- **Automated Retraining Engine**: Configurable trigger policies with production comparison safeguards.
- **Enterprise RBAC & Security**: 7-tier role-based access control, granular permission checks, Argon2 password hashing, JWT token rotation.
- **Modern Observability**: Prometheus metrics exporter, Grafana dashboards, structured JSON logging.
- **Developer & Ops Tooling**: `churnctl` CLI, Docker Compose orchestration, AWS Terraform/CloudFormation templates, and exhaustive tests.


## Installation

Ensure you have Python 3.10+, Node.js 18+, and Docker installed.

```bash
# Setup Python environment
python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# Setup Frontend environment (if applicable)
npm install
```

## Build

To build the project containers and application assets:

```bash
# Build containers
docker compose build

# Build frontend production bundle
npm run build
```

## Run

To start the full platform services:

```bash
# Start Docker services
docker compose up -d

# Execute test suite
pytest tests/ -v
```

## Dependencies

The project dependencies are specified in:
- `requirements.txt` / `pyproject.toml` (Python backend & ML services)
- `package.json` / `package-lock.json` (Frontend UI & TypeScript tooling)
- `docker-compose.yml` (Database, Cache, and Infrastructure services)

Make sure all prerequisites are installed before starting the application.

## Usage

1. Backend API Swagger Docs: `http://localhost:8000/docs`
2. Frontend Dashboard: `http://localhost:5173` (or `http://localhost:8080`)
3. CLI & Metric Verification: `python scripts/count_loc.py`
