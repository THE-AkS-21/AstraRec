# ✨ AstraRec: Cloud-Native Hybrid Recommendation Engine

AstraRec is an enterprise-grade, cloud-native recommendation and analytics platform. It demonstrates a fully decoupled microservices architecture, featuring an automated ETL data pipeline, a hybrid machine learning engine (Collaborative Filtering + Content-Based Filtering), a high-performance FastAPI serving layer, and an interactive Streamlit dashboard.

Designed with **Google Cloud Platform (GCP)** deployment in mind, the infrastructure is fully containerised and compiled for `linux/amd64` compatibility to integrate seamlessly with Google Kubernetes Engine (GKE) or Cloud Run.

---

## 🏗️ System Architecture

The project is broken into distinct, decoupled pipelines that mirror production ML systems:

1. **Data Ingestion & ETL (`src/data/`)** — Generates high-volume mock user interactions and processes them into normalised dense matrices and rich metadata files.
2. **ML Training (`src/models/`)** — Trains a hybrid algorithm using Matrix Factorization (SVD) for collaborative filtering and TF-IDF / Cosine Similarity for content-based filtering.
3. **Serving API (`src/api/`)** — A FastAPI microservice that loads the trained model into memory on startup and exposes low-latency REST endpoints.
4. **Presentation UI (`src/ui/`)** — A Streamlit dashboard that interacts strictly via REST API contracts to display user analytics and real-time recommendations.

---

## 🚀 Key Features

- **Hybrid Recommendation Algorithm** — Combines user behaviour (SVD) and item metadata (TF-IDF) to mitigate the cold-start problem and improve recommendation relevance.
- **Asynchronous API** — Built with FastAPI and Uvicorn, utilising `lifespan` context managers for safe model loading before accepting traffic.
- **Strict Decoupling** — The frontend UI contains zero data-processing logic and relies entirely on API calls for user history, metadata, and ML inference.
- **Cross-Platform Dockerisation** — Explicitly targets `linux/amd64` across all Dockerfiles to prevent `exec format` errors when deploying from ARM64 (Apple Silicon) machines to cloud environments.

---

## 🛠️ Technology Stack

| Layer | Libraries / Tools |
|---|---|
| Machine Learning | Scikit-Learn, SciPy (Sparse SVD), NumPy, Pandas |
| Backend API | Python 3.10, FastAPI, Pydantic v2, Uvicorn |
| Frontend UI | Streamlit, Plotly Express, Requests |
| Infrastructure | Docker, Docker Compose |

---

## ⚙️ Local Setup & Execution

> **Important:** Steps 3 and 4 (ETL and model training) must be completed *before* running Docker Compose. The Dockerfiles use `COPY . .` to bundle the generated artifacts (`data/processed/` and `models/`) into the container images at build time.

### 1. Prerequisites

- Python 3.10+
- Docker & Docker Compose

### 2. Clone and Install Dependencies

```bash
git clone https://github.com/THE-AkS-21/AstraRec.git
cd AstraRec
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Generate Data (ETL Pipeline)

Runs the ETL script to generate 50,000 mock interaction events, normalise the data, and write the required CSV artifacts to `data/processed/`.

```bash
python src/data/etl_pipeline.py
```

**Expected output:**

```
data/
└── processed/
    ├── item_metadata.csv
    └── users_items_matrix.csv
```

### 4. Train the ML Model

Trains the Matrix Factorization (SVD) and TF-IDF models, then serialises the fitted hybrid recommender to `models/hybrid_recommender.pkl`.

```bash
python src/models/hybrid_recommender.py
```

**Expected output:**

```
models/
└── hybrid_recommender.pkl
```

### 5. Launch the Microservices

Build and start both the FastAPI backend and the Streamlit frontend via Docker Compose. The two containers share an isolated bridge network (`astra-network`) so the frontend can reach the backend at `http://backend:8000` without exposing internal traffic to the host.

```bash
docker-compose up --build
```

### 6. Access the Application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Swagger Docs | http://localhost:8000/docs |
| FastAPI ReDoc | http://localhost:8000/redoc |

---

## 📡 API Reference

The backend service runs on port `8000` and exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Kubernetes-friendly liveness probe. Returns `model_loaded` status. |
| `GET` | `/recommend/{user_id}?top_k=5` | Runs the hybrid inference engine and returns the top K item IDs. |
| `GET` | `/users` | Returns all valid user IDs (used to populate the UI dropdown). |
| `GET` | `/user/{user_id}/history` | Returns a user's interaction history with enriched item metadata. |
| `POST` | `/items/batch` | Accepts a JSON list of item IDs and returns their catalogue metadata. |

### Example: Get Recommendations

```bash
curl "http://localhost:8000/recommend/42?top_k=5"
```

```json
{
  "user_id": 42,
  "top_k": 5,
  "recommendations": [318, 27, 451, 89, 202]
}
```

### Example: Batch Metadata Fetch

```bash
curl -X POST "http://localhost:8000/items/batch" \
     -H "Content-Type: application/json" \
     -d '[318, 27, 451, 89, 202]'
```

---

## 📂 Project Structure

```text
AstraRec/
├── data/
│   └── processed/                  # Auto-generated by ETL pipeline (not committed)
│       ├── item_metadata.csv
│       └── users_items_matrix.csv
├── models/
│   └── hybrid_recommender.pkl      # Serialised ML artifact (not committed)
├── src/
│   ├── __init__.py
│   ├── api/
│   │   └── main.py                 # FastAPI backend service
│   ├── data/
│   │   ├── __init__.py
│   │   └── etl_pipeline.py         # Data generator & ETL logic
│   ├── models/
│   │   ├── __init__.py
│   │   └── hybrid_recommender.py   # Hybrid ML algorithm (SVD + TF-IDF)
│   └── ui/
│       └── app.py                  # Streamlit dashboard
├── backend.Dockerfile              # Backend container spec (linux/amd64)
├── frontend.Dockerfile             # Frontend container spec (linux/amd64)
├── docker-compose.yml              # Multi-container orchestration
├── requirements.txt                # Python dependencies
└── README.md
```

---

## 🧠 How the Hybrid Algorithm Works

The recommendation score for each item is a configurable weighted blend of two independent signals:

```
final_score = cf_weight × CF_score + (1 − cf_weight) × CBF_score
```

| Component | Technique | What it captures |
|---|---|---|
| **Collaborative Filtering (CF)** | Truncated SVD on the user-item matrix | "Users who liked what you liked also liked X" |
| **Content-Based Filtering (CBF)** | TF-IDF + Cosine Similarity on item descriptions | "Items semantically similar to your taste profile" |

Both component scores are min-max scaled to `[0, 1]` before blending so that SVD reconstructions and cosine similarities — which live on completely different numeric scales — can be combined without distortion.

Items the user has already interacted with are masked to `−∞` before the final ranking step, ensuring they never appear in the top-K output.

---

## 🐳 Docker Details

Both services are built from `python:3.10-slim` and pinned to `linux/amd64` to ensure compatibility with GCP Cloud Run and GKE nodes, which run on `x86_64` hosts regardless of the developer's local architecture.

```
backend.Dockerfile   →  uvicorn src.api.main:app  (port 8000)
frontend.Dockerfile  →  streamlit run src/ui/app.py  (port 8501)
```

The `docker-compose.yml` places both services on a shared `astra-network` bridge, so the frontend can resolve the backend by service name. The `depends_on` directive ensures the backend container starts before the frontend.

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
