"""
AstraRec FastAPI Service
========================
This module exposes the trained HybridRecommender as an HTTP API and also
provides supporting endpoints that the Streamlit UI uses to fetch user history
and item metadata.

Endpoint summary
----------------
GET  /health                     – liveness/readiness probe
GET  /recommend/{user_id}        – core recommendation engine
GET  /users                      – list of valid user IDs (for the UI dropdown)
GET  /user/{user_id}/history     – a user's past interactions with metadata
POST /items/batch                – bulk metadata fetch by item ID list

Lifecycle
---------
The trained model is loaded once at startup via FastAPI's ``lifespan``
context manager and held in a module-level global for the lifetime of the
process.  This avoids the overhead of deserialising the pickle on every
request, which would add hundreds of milliseconds of latency.

The two CSVs (``item_metadata.csv`` and ``users_items_matrix.csv``) are also
loaded at module import time and kept in memory.  In production these would
be served from a caching layer (e.g. Redis) or a relational database, but
for development the in-memory approach keeps the dependency footprint small.
"""

import logging
from contextlib import asynccontextmanager
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import pandas as pd

# Import the HybridRecommender class explicitly before any pickle.load()
# call is made.  pickle reconstructs objects by looking up the class by its
# fully-qualified name at deserialization time — if this import is missing,
# the load will raise an AttributeError even though the file exists.
import sys

# Resolve the project root from this file's location so that relative
# imports work regardless of the current working directory.
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.models.hybrid_recommender import HybridRecommender

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("AstraRec_API")

# Module-level singleton; populated during startup, cleared on shutdown.
recommender_model: Optional[HybridRecommender] = None


# ---------------------------------------------------------------------------
# Lifespan Management (Startup & Shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the lifecycle of expensive, shared resources for the FastAPI app.

    FastAPI's ``lifespan`` context manager is the modern replacement for the
    deprecated ``@app.on_event("startup")`` / ``@app.on_event("shutdown")``
    decorators.  Everything before the ``yield`` runs once at startup;
    everything after runs once at shutdown.

    On startup we load the trained model pickle into the module-level
    ``recommender_model`` global.  Holding it in a global (rather than, say,
    ``app.state``) means prediction endpoints can access it with a single
    name lookup and without needing a dependency injection chain.

    If the model file is missing (e.g. the training job has not been run
    yet), we log an error but do not raise.  This keeps the API process alive
    so that health checks continue to respond — alerting on
    ``model_loaded: false`` is cleaner than crashing the pod on cold deploys.

    Args:
        app (FastAPI): The FastAPI application instance (injected by the
            framework; not used directly here).

    Yields:
        None: Control is returned to FastAPI, which then serves traffic.
            Cleanup code after the yield runs when the server shuts down.
    """
    global recommender_model
    model_path = BASE_DIR / "models" / "hybrid_recommender.pkl"

    logger.info("Starting up AstraRec API...")
    try:
        logger.info(f"Loading recommendation model from {model_path}")
        recommender_model = HybridRecommender.load_model(str(model_path))
        logger.info("Model loaded successfully. Ready to serve traffic.")
    except Exception as e:
        logger.error(
            f"Failed to load model on startup. "
            f"Ensure the model has been trained. Details: {e}"
        )
        # In a strict production environment you might re-raise here to
        # prevent the Kubernetes pod from entering a Ready state before the
        # model is available.  For now we stay permissive to make local
        # development smoother.

    yield  # --- Application is running and handling requests ---

    logger.info("Shutting down AstraRec API...")
    # Release the model reference so the garbage collector can reclaim the
    # memory.  In practice this matters most in test environments that spin
    # up and tear down the app repeatedly in the same process.
    recommender_model = None


# ---------------------------------------------------------------------------
# FastAPI App Initialisation
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AstraRec Recommendation API",
    description="REST API for serving hybrid recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS is left open for development convenience.
# Before going to production, restrict allow_origins to the specific domain(s)
# that host the frontend to prevent cross-site request abuse.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: restrict to specific domains in production
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class RecommendationResponse(BaseModel):
    """
    Response schema for the /recommend endpoint.

    Attributes:
        user_id (int): The user the recommendations were generated for.
        top_k (int): The number of recommendations that were requested.
        recommendations (List[int]): Ordered list of recommended item IDs,
            most relevant first.
    """
    user_id: int = Field(..., description="The ID of the user requesting recommendations.")
    top_k: int = Field(..., description="The number of recommendations requested.")
    recommendations: List[int] = Field(..., description="List of recommended item IDs.")


class HealthResponse(BaseModel):
    """
    Response schema for the /health endpoint.

    Attributes:
        status (str): Human-readable operational status (always ``"healthy"``
            while the process is alive).
        model_loaded (bool): ``True`` if the ML model pickle was successfully
            deserialised at startup.  A load balancer or Kubernetes readiness
            probe can gate traffic on this field.
    """
    status: str = Field(..., description="API operational status.")
    model_loaded: bool = Field(
        ...,
        description="Indicates if the ML model is successfully loaded in memory.",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> dict:
    """
    Liveness and readiness probe for load balancers and Kubernetes.

    Returns:
        dict: A payload conforming to ``HealthResponse``.  The
            ``model_loaded`` field allows orchestration platforms to hold
            traffic until the model has been deserialised.
    """
    return {
        "status": "healthy",
        "model_loaded": recommender_model is not None,
    }


@app.get("/recommend/{user_id}", response_model=RecommendationResponse, tags=["Recommendations"])
async def get_recommendations(
    user_id: int,
    top_k: int = Query(
        5, ge=1, le=50,
        description="Number of items to recommend (1–50).",
    ),
) -> dict:
    """
    Generates personalised item recommendations for a known user.

    The endpoint delegates entirely to ``HybridRecommender.predict()``, which
    blends Collaborative Filtering (SVD) and Content-Based Filtering (TF-IDF)
    scores.  The model must have been loaded at startup; if it is not,
    the endpoint returns 503 rather than 500 to signal that the condition is
    transient and the caller should retry after a delay.

    Args:
        user_id (int): The ID of the user to recommend items for.
        top_k (int): How many recommendations to return.  Constrained to
            [1, 50] to prevent accidentally returning the entire catalogue.

    Returns:
        dict: A payload conforming to ``RecommendationResponse``, containing
            the ordered list of recommended item IDs.

    Raises:
        HTTPException(503): If the recommendation model is not loaded.
        HTTPException(404): If ``user_id`` was not seen during model training
            (cold-start user).
        HTTPException(500): For any unexpected runtime error inside the model.
    """
    if recommender_model is None:
        logger.error("Recommendation request received, but model is not loaded.")
        raise HTTPException(
            status_code=503,
            detail="Service Unavailable: Recommendation engine is not loaded.",
        )

    try:
        # The model's predict method operates on plain Python / NumPy types,
        # so there is no need to offload it to a thread pool — it does not
        # perform I/O and releases the GIL during the NumPy matrix multiply.
        recommendations = recommender_model.predict(user_id=user_id, top_k=top_k)

        return {
            "user_id": user_id,
            "top_k": top_k,
            "recommendations": recommendations,
        }

    except ValueError as ve:
        # HybridRecommender.predict() raises ValueError explicitly for
        # users not present in the training matrix (cold-start scenario).
        # We surface this as a 404 so callers can implement a fallback
        # (e.g. returning globally popular items) rather than treating it
        # as an unexpected server error.
        logger.warning(f"Recommendation failed for user {user_id}: {ve}")
        raise HTTPException(status_code=404, detail=str(ve))

    except Exception as e:
        logger.error(
            f"Unexpected error during recommendation for user {user_id}: {e}"
        )
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error processing recommendations.",
        )


# Load the two supporting datasets into module-level memory at import time.
# In production these would live in a database or cache, but keeping them
# in-process eliminates a network round-trip for every UI request and makes
# local development dependency-free.
metadata_df = pd.read_csv(BASE_DIR / "data" / "processed" / "item_metadata.csv")
matrix_df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "users_items_matrix.csv",
    index_col=0,
)


@app.get("/users", tags=["Data"])
async def get_all_users() -> dict:
    """
    Returns the list of user IDs that exist in the interaction matrix.

    This is used by the Streamlit UI to populate the user-selection dropdown
    with only valid IDs, preventing the user from entering an ID that would
    trigger a cold-start 404 from the recommendation endpoint.

    Returns:
        dict: ``{"users": [<user_id>, ...]}``, where each element is an
            integer user ID from the training matrix index.
    """
    return {"users": matrix_df.index.tolist()}


@app.get("/user/{user_id}/history", tags=["Data"])
async def get_user_history(user_id: int) -> dict:
    """
    Returns a user's interaction history enriched with item metadata.

    The history is assembled by joining the user's row in the interaction
    matrix (which contains normalised rating scores) against the item
    metadata catalogue.  Only items with a score > 0 are returned — zeros
    mean the user has never interacted with that item.

    Args:
        user_id (int): The user whose history to retrieve.

    Returns:
        dict: ``{"user_id": <int>, "history": [<item_dict>, ...]}``.
            Each item dict contains the metadata columns (``item_id``,
            ``category``, ``description``) plus a ``rating_score`` field
            from the interaction matrix.

    Raises:
        HTTPException(404): If ``user_id`` is not present in the matrix index.
    """
    if user_id not in matrix_df.index:
        raise HTTPException(status_code=404, detail="User not found.")

    # Pull the user's full row; non-zero entries indicate past interactions.
    user_series = matrix_df.loc[user_id]
    interacted_ids = user_series[user_series > 0].index.astype(int).tolist()

    # Enrich each interacted item ID with catalogue metadata and append the
    # specific rating score so the UI can sort by engagement strength.
    history = []
    for item_id in interacted_ids:
        item_data = metadata_df[metadata_df['item_id'] == item_id].iloc[0].to_dict()
        # The matrix uses string column headers (CSV serialisation), so we
        # look up using the string form of the item ID here.
        item_data['rating_score'] = user_series[str(item_id)]
        history.append(item_data)

    return {"user_id": user_id, "history": history}


@app.post("/items/batch", tags=["Data"])
async def get_items_batch(item_ids: List[int]) -> dict:
    """
    Fetches catalogue metadata for a batch of item IDs in a single request.

    Used by the Streamlit UI after receiving a list of recommended item IDs
    from ``/recommend``.  Batching avoids one HTTP round-trip per item, which
    would be noticeably slow when Top-K is large.

    Args:
        item_ids (List[int]): A list of item IDs to look up.  IDs that do
            not exist in the catalogue are silently omitted from the response.

    Returns:
        dict: ``{"items": [<item_dict>, ...]}``.  Each item dict contains
            the columns from ``item_metadata.csv``.
    """
    items = (
        metadata_df[metadata_df['item_id'].isin(item_ids)]
        .to_dict(orient="records")
    )
    return {"items": items}


# ---------------------------------------------------------------------------
# Execution Entry Point (local development only)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    # ``reload=True`` tells uvicorn to watch for source-file changes and
    # restart automatically — useful during development but must be disabled
    # in production (it adds overhead and can cause issues with GPU memory).
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
