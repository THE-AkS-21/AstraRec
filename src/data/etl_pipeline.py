"""
AstraRec ETL Pipeline
=====================
This module is responsible for the first stage of the ML pipeline: getting raw
(or simulated) data into a shape that the HybridRecommender can consume.

The pipeline has two logical stages:

    1. **Extract / Generate** – ``generate_mock_data`` simulates the kind of
       event-stream data you would pull from a data warehouse in a real system
       (user clicks, ratings, purchases).

    2. **Transform & Load** – ``run_etl`` cleans and normalises the raw
       interactions, then materialises two CSV artifacts that act as the
       contract between this module and the model-training code:
           - ``item_metadata.csv``   – catalogue of items with text features
           - ``users_items_matrix.csv`` – dense user × item rating matrix

Design note: keeping the two stages separate means the ETL can be swapped out
for a real data source (e.g. a Spark job or a dbt pipeline) without touching
the model training code at all.
"""

import pandas as pd
import numpy as np
import logging
import time
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration & Logging Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("AstraRec_ETL")

# Resolve paths relative to this script's location so the pipeline works
# regardless of where it is invoked from (CLI, Docker, notebook, etc.).
BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"


# ---------------------------------------------------------------------------
# Mock Data Generation
# ---------------------------------------------------------------------------
def generate_mock_data(
    num_users: int = 1000,
    num_items: int = 500,
    num_interactions: int = 50000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates a synthetic dataset that mirrors a real e-commerce event stream.

    In production this step would be replaced by a query against a data
    warehouse (e.g. BigQuery or Redshift).  The distribution of event types
    (60 % clicks, 30 % ratings, 10 % purchases) is intentionally skewed to
    reflect realistic user behaviour — most users browse without rating.

    Args:
        num_users (int): Number of unique synthetic users to create.
            Defaults to 1000.
        num_items (int): Number of unique catalogue items to create.
            Defaults to 500.
        num_interactions (int): Total interaction events to generate across
            all users and items.  Defaults to 50000.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A two-element tuple containing:
            - ``items_df``        – item catalogue with 'item_id', 'category',
              and 'description' columns.
            - ``interactions_df`` – event log with 'user_id', 'item_id',
              'event_type', 'rating' (NaN for non-rating events), and
              'timestamp' columns.
    """
    logger.info(
        f"Generating mock data: {num_users} users, "
        f"{num_items} items, {num_interactions} interactions."
    )
    start_time = time.time()

    # --- Item Catalogue ---
    # Using NumPy for vectorised construction avoids a slow Python-level loop
    # over potentially hundreds of thousands of items.
    categories = ['Electronics', 'Books', 'Clothing', 'Home', 'Sports', 'Toys']
    item_ids = np.arange(1, num_items + 1)
    item_categories = np.random.choice(categories, size=num_items)

    # np.core.defchararray.add is the C-level equivalent of a Python
    # f-string loop — orders of magnitude faster for large catalogues.
    item_descriptions = np.core.defchararray.add(
        "Description for item ", item_ids.astype(str)
    )

    items_df = pd.DataFrame({
        'item_id': item_ids,
        'category': item_categories,
        'description': item_descriptions,
    })

    # --- Interaction Events ---
    user_ids = np.random.randint(1, num_users + 1, size=num_interactions)
    interacted_item_ids = np.random.randint(1, num_items + 1, size=num_interactions)

    # The 60/30/10 split models realistic engagement: most users only click,
    # a third provide explicit ratings, and purchases are rare signals.
    event_types = np.random.choice(
        ['click', 'rating', 'purchase'],
        size=num_interactions,
        p=[0.6, 0.3, 0.1],
    )

    # Ratings only make sense for 'rating' events, so we use np.where to
    # assign NaN for every other event type in a single vectorised pass —
    # this avoids a conditional Python loop and stays at C execution speed.
    raw_ratings = np.random.randint(1, 6, size=num_interactions).astype(float)
    ratings = np.where(event_types == 'rating', raw_ratings, np.nan)

    # Spread events backwards from now so that timestamp ordering is
    # meaningful for any downstream recency-weighting logic.
    timestamps = pd.date_range(
        end=pd.Timestamp.now(), periods=num_interactions, freq='min'
    )

    interactions_df = pd.DataFrame({
        'user_id': user_ids,
        'item_id': interacted_item_ids,
        'event_type': event_types,
        'rating': ratings,
        'timestamp': timestamps,
    })

    logger.info(
        f"Mock data generation complete in {time.time() - start_time:.4f} seconds."
    )
    return items_df, interactions_df


# ---------------------------------------------------------------------------
# ETL Processing
# ---------------------------------------------------------------------------
def run_etl(
    items_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """
    Transforms raw interaction data into ML-ready artifacts and persists them.

    The core transformation steps are:

        1. **Filter** – discard clicks and purchases; only explicit rating
           events carry a meaningful signal for the CF model.
        2. **Normalise** – apply min-max scaling so all ratings fall in
           [0, 1].  This prevents users who rate on a 1–5 scale from
           dominating users who only ever give 4s or 5s.
        3. **Aggregate** – a user can rate the same item more than once
           (e.g. after a return), so we average duplicate (user, item) pairs
           before pivoting to avoid ambiguity.
        4. **Pivot** – reshape from long format (one row per event) to wide
           format (one row per user, one column per item), filling gaps with
           zero.  The zero convention is important: it signals "no
           interaction" rather than "neutral rating", which the SVD code
           accounts for via demeaning.

    Args:
        items_df (pd.DataFrame): Raw item catalogue, as returned by
            ``generate_mock_data``.
        interactions_df (pd.DataFrame): Raw event log, as returned by
            ``generate_mock_data``.
        output_dir (Path): Directory where the two CSV artifacts will be
            written.  Defaults to ``data/processed/`` relative to the
            project root.

    Returns:
        None: Side-effect only — writes two CSV files to ``output_dir``.
    """
    logger.info("Starting ETL process...")
    start_time = time.time()

    # Create the output directory if it doesn't already exist.
    # exist_ok=True means this is idempotent — safe to re-run.
    os.makedirs(output_dir, exist_ok=True)

    # --- Write artifact: item_metadata.csv ---
    # Persisted as-is to data/processed/; the content-based model reads this
    # directly during training to build the TF-IDF feature matrix.
    logger.info("Processing item metadata...")
    item_metadata_path = output_dir / "item_metadata.csv"
    items_df.to_csv(item_metadata_path, index=False)

    # --- Transform: Filter to Rating Events Only ---
    # Click and purchase events do not carry a numeric score, so they cannot
    # be used directly by the SVD model.  A more sophisticated pipeline might
    # convert purchases into implicit ratings (e.g. purchase = 1.0), but
    # that is out of scope for this version.
    logger.info("Normalising ratings and building user-item matrix...")
    ratings_df = interactions_df[interactions_df['event_type'] == 'rating'].copy()

    # --- Transform: Min-Max Normalisation ---
    min_rating = ratings_df['rating'].min()
    max_rating = ratings_df['rating'].max()

    if max_rating > min_rating:
        # Standard min-max formula: scales the range to [0, 1].
        ratings_df.loc[:, 'normalized_rating'] = (
            (ratings_df['rating'] - min_rating) / (max_rating - min_rating)
        )
    else:
        # Edge case: if all ratings are identical the denominator is zero.
        # Assigning 1.0 treats every item as equally (maximally) liked, which
        # is a safe fallback when there is no variance to learn from.
        ratings_df.loc[:, 'normalized_rating'] = 1.0

    # --- Transform: Aggregate Duplicate (user, item) Pairs ---
    # A user may have rated the same item multiple times (e.g. re-purchase or
    # amended review).  Taking the mean is a fair and simple policy; taking
    # the latest rating would be more complex and is not worth the added
    # brittleness at this stage.
    agg_ratings = (
        ratings_df
        .groupby(['user_id', 'item_id'])['normalized_rating']
        .mean()
        .reset_index()
    )

    # --- Transform: Pivot to Dense User-Item Matrix ---
    # The resulting DataFrame has users as rows and item IDs as columns.
    # Filling with 0 (rather than NaN) is a deliberate choice: the SVD
    # implementation treats zero as "unrated" during demeaning, not as a
    # negative signal.
    user_item_matrix = agg_ratings.pivot(
        index='user_id',
        columns='item_id',
        values='normalized_rating',
    ).fillna(0)

    # --- Write artifact: users_items_matrix.csv ---
    # The dense pivot table is written to data/processed/ and serves as the
    # primary input for SVD-based collaborative filtering during training.
    matrix_path = output_dir / "users_items_matrix.csv"
    user_item_matrix.to_csv(matrix_path)

    logger.info(f"ETL complete in {time.time() - start_time:.4f} seconds.")
    logger.info(
        f"Artifacts saved locally to:\n"
        f" - {item_metadata_path}\n"
        f" - {matrix_path}"
    )


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Generate synthetic data (replace with a real data loader in production).
    items, interactions = generate_mock_data(
        num_users=1000, num_items=500, num_interactions=50000
    )

    # Transform and persist to data/processed/ so the model-training script
    # can pick up the artifacts without any coupling to this module.
    run_etl(items, interactions)
