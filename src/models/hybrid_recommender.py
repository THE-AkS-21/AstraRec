"""
AstraRec Hybrid Recommendation Engine
======================================
This module implements a two-signal hybrid recommender that blends:

    * **Collaborative Filtering (CF)** via Truncated Singular Value
      Decomposition (SVD) — "users who liked what you liked also liked X".
    * **Content-Based Filtering (CBF)** via TF-IDF cosine similarity —
      "items whose descriptions match your taste profile score highly".

Why hybrid?
-----------
Neither technique is complete on its own.  SVD suffers when a user has very
few interactions (the sparse-data problem), while TF-IDF cannot surface
serendipitous cross-category discoveries.  Blending the two scores via a
configurable weight gives operators a single dial to tune exploration vs.
exploitation without retraining the underlying models.

Workflow:
    1. Run ``etl_pipeline.py`` to materialise the CSV artifacts.
    2. Instantiate ``HybridRecommender`` and call ``fit()``.
    3. Call ``predict()`` for any known user.
    4. Persist the trained object with ``save_model()`` so the API can load
       it at startup without needing to retrain on every deploy.
"""

import pandas as pd
import numpy as np
import pickle
import logging
from typing import List
from pathlib import Path
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("AstraRec_Research")


class HybridRecommender:
    """
    Hybrid recommendation engine combining Matrix Factorization (CF) and
    TF-IDF Content-Based Filtering (CBF).

    The final recommendation score for each item is a weighted sum:

        score = cf_weight * CF_score + (1 - cf_weight) * CBF_score

    Both component scores are min-max scaled to [0, 1] before blending so
    that the relative magnitudes of SVD reconstructions and cosine
    similarities do not distort the final ranking.

    Attributes:
        cf_weight (float): Weight given to the collaborative filtering score.
            Must be in [0.0, 1.0].  The content-based weight is the
            complement (``1 - cf_weight``).
        cbf_weight (float): Derived complement of ``cf_weight``.
        latent_factors (int): Number of latent dimensions for SVD.  Higher
            values capture more nuance but increase memory and compute cost.
        user_item_matrix (pd.DataFrame | None): Dense user × item matrix
            loaded during ``fit()``.
        item_ids (np.ndarray | None): Ordered array of item IDs corresponding
            to the matrix columns; used to map prediction indices back to
            real catalogue IDs.
        user_ids (np.ndarray | None): Ordered array of user IDs corresponding
            to the matrix rows.
        U (np.ndarray | None): Left singular vectors from SVD (users in
            latent space).
        sigma (np.ndarray | None): Diagonal matrix of singular values from
            SVD.
        Vt (np.ndarray | None): Right singular vectors from SVD (items in
            latent space).
        user_ratings_mean (np.ndarray | None): Per-user mean rating used for
            demeaning before SVD and re-adding after reconstruction.
        tfidf_matrix (scipy.sparse.csr_matrix | None): TF-IDF feature matrix
            for all items, one row per item.
        vectorizer (TfidfVectorizer): Fitted sklearn vectorizer for
            transforming item text into TF-IDF vectors.
    """

    def __init__(self, cf_weight: float = 0.5, latent_factors: int = 50):
        """
        Initialises the recommender with blending weights and SVD parameters.

        The model is not usable until ``fit()`` has been called — the
        attributes below are placeholders that will be populated during
        training.

        Args:
            cf_weight (float): Fraction of the final score contributed by
                Collaborative Filtering.  ``0.0`` means pure content-based;
                ``1.0`` means pure collaborative.  Defaults to ``0.5``
                (equal blend).
            latent_factors (int): Number of latent dimensions (``k``) to
                retain in the SVD decomposition.  More factors = better
                reconstruction fidelity, but diminishing returns past ~50 for
                typical recommendation datasets.  Defaults to ``50``.
        """
        self.cf_weight = cf_weight
        # Derived immediately so callers never have to compute the complement.
        self.cbf_weight = 1.0 - cf_weight
        self.latent_factors = latent_factors

        # --- Internal State (populated by fit()) ---
        self.user_item_matrix = None
        self.item_ids = None
        self.user_ids = None

        # --- Collaborative Filtering Artifacts (populated by _fit_cf) ---
        self.U = None          # Users in latent space  (n_users  × k)
        self.sigma = None      # Diagonal singular value matrix  (k × k)
        self.Vt = None         # Items in latent space  (k × n_items)
        self.user_ratings_mean = None  # Per-user mean for demeaning

        # --- Content-Based Artifacts (populated by _fit_cbf) ---
        self.tfidf_matrix = None

        # Cap at 5000 features to keep the cosine similarity step tractable
        # on commodity hardware; English stop-words are stripped because they
        # add noise (e.g. "for", "the") without semantic value.
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    # -----------------------------------------------------------------------
    # Public Training Interface
    # -----------------------------------------------------------------------
    def fit(self, matrix_path: str, metadata_path: str) -> None:
        """
        Trains both the CF and CBF sub-models from the ETL-produced artifacts.

        This method is the single entry point for training.  It orchestrates
        loading, aligning, and delegating to the two private fitting methods.
        Keeping those private means callers only need to know about one
        method, and we can swap out the underlying algorithms without
        breaking the public API.

        Args:
            matrix_path (str): Absolute or relative path to the
                ``users_items_matrix.csv`` file produced by the ETL pipeline.
                Expected format: CSV with ``user_id`` as the row index and
                ``item_id`` values as column headers.
            metadata_path (str): Absolute or relative path to
                ``item_metadata.csv``.  Expected columns: ``item_id``,
                ``category``, ``description``.

        Raises:
            FileNotFoundError: If either CSV path does not exist on disk.
            ValueError: If the metadata file is missing required columns
                (``item_id``, ``category``, ``description``).
        """
        logger.info("Loading datasets into memory...")

        # --- Load User-Item Matrix ---
        self.user_item_matrix = pd.read_csv(matrix_path, index_col=0)
        self.user_ids = self.user_item_matrix.index.values

        # Cast column headers to int so they can be returned as proper item
        # IDs later, rather than numeric strings.
        self.item_ids = self.user_item_matrix.columns.astype(int).values

        # --- Load and Align Item Metadata ---
        metadata_df = pd.read_csv(metadata_path)

        # Critically, the metadata must be reindexed to match the exact
        # column order of the user-item matrix.  If it is not aligned, the
        # TF-IDF row for item X will be at a different position than the
        # matrix column for item X, and the dot-product user profile will be
        # meaningless.
        metadata_df = (
            metadata_df
            .set_index('item_id')
            .reindex(self.item_ids)
            .reset_index()
        )

        logger.info(
            f"Training Matrix Factorization (Latent Factors: {self.latent_factors})..."
        )
        self._fit_collaborative_filtering()

        logger.info("Training Content-Based TF-IDF Model...")
        self._fit_content_based(metadata_df)

        logger.info("Model fitting complete.")

    # -----------------------------------------------------------------------
    # Private Training Helpers
    # -----------------------------------------------------------------------
    def _fit_collaborative_filtering(self) -> None:
        """
        Decomposes the user-item matrix using Truncated SVD.

        Mathematical context
        --------------------
        SVD factorises the rating matrix R into three matrices:

            R ≈ U · Σ · Vt

        where U maps users to a ``k``-dimensional latent space, Σ captures
        the "importance" of each dimension, and Vt maps items to the same
        latent space.  Multiplying them back together gives a *dense*
        prediction for every (user, item) pair, including those the user has
        never seen.

        Why demean?
        -----------
        Raw ratings are centred on each user's personal mean before
        decomposition.  This removes the systematic bias of users who rate
        everything 5/5 vs. those who never go above 3/5, which would
        otherwise dominate the latent factors.  The mean is added back during
        prediction to restore the absolute scale.

        Why ``scipy.sparse.linalg.svds`` instead of ``np.linalg.svd``?
        ---------------------------------------------------------------
        ``svds`` computes only the top-``k`` singular values/vectors without
        materialising the full decomposition, making it substantially faster
        and more memory-efficient for large sparse matrices.
        """
        matrix_values = self.user_item_matrix.values.astype(float)

        # Compute each user's average rating across all items they rated.
        # This is used both for demeaning before SVD and for recentering
        # the predictions afterwards.
        self.user_ratings_mean = np.mean(matrix_values, axis=1)

        # Subtract the user mean from every row so the SVD sees variance
        # rather than absolute rating levels.
        matrix_demeaned = matrix_values - self.user_ratings_mean.reshape(-1, 1)

        # svds requires k < min(n_rows, n_cols), so we clamp the number of
        # latent factors in case the dataset is smaller than the default.
        k = min(self.latent_factors, min(matrix_values.shape) - 1)
        U, sigma, Vt = svds(matrix_demeaned, k=k)

        # svds returns sigma as a 1-D array; convert to a diagonal matrix so
        # we can use standard matrix multiplication in predict().
        self.sigma = np.diag(sigma)
        self.U = U
        self.Vt = Vt

    def _fit_content_based(self, metadata_df: pd.DataFrame) -> None:
        """
        Builds a TF-IDF feature matrix from item catalogue text.

        The intuition here is that an item's category and description together
        provide a rich semantic fingerprint.  By concatenating them we let the
        vectoriser treat both fields as a single document, so "Electronics"
        appearing in the category contributes to the same TF-IDF vocabulary
        as "battery" or "charger" in the description.

        Args:
            metadata_df (pd.DataFrame): Item metadata aligned to the
                user-item matrix column order (as prepared in ``fit()``).
                Must contain ``category`` and ``description`` columns.
        """
        # Concatenate category and description into a single text field.
        # fillna('') ensures that missing values in either column do not
        # propagate as NaN into the vectoriser, which would raise an error.
        metadata_df['combined_features'] = (
            metadata_df['category'].fillna('') + " " +
            metadata_df['description'].fillna('')
        )

        # fit_transform produces a sparse (n_items × n_features) matrix.
        # Keeping it sparse saves significant memory for large catalogues.
        self.tfidf_matrix = self.vectorizer.fit_transform(
            metadata_df['combined_features']
        )

    # -----------------------------------------------------------------------
    # Public Prediction Interface
    # -----------------------------------------------------------------------
    def predict(self, user_id: int, top_k: int = 5) -> List[int]:
        """
        Returns the top-K item IDs a user is most likely to engage with.

        This method runs a six-step pipeline on each call:

            1. **CF reconstruction** – reconstruct this user's predicted
               rating for every item by multiplying back through the SVD
               factors.
            2. **CBF profile projection** – build a TF-IDF "taste profile"
               by weighting all item vectors by the user's past ratings, then
               compute cosine similarity against every item.
            3. **Normalisation** – scale both score vectors independently to
               [0, 1] so they are commensurable before blending.
            4. **Hybrid aggregation** – blend the two normalised score
               vectors using the configured weights.
            5. **Already-seen filtering** – set the score for items the user
               has already interacted with to ``-∞`` so they can never appear
               in the top-K results.
            6. **Top-K selection** – sort descending and map indices back to
               real catalogue item IDs.

        Args:
            user_id (int): The user to generate recommendations for.  Must
                exist in the training matrix.
            top_k (int): Number of item recommendations to return.
                Defaults to ``5``.

        Returns:
            List[int]: Ordered list of ``top_k`` item IDs, most recommended
                first.

        Raises:
            ValueError: If ``user_id`` was not present in the training data.
                Cold-start users (new users with no history) must be handled
                by a separate fallback strategy — e.g. returning globally
                popular items.
        """
        if user_id not in self.user_ids:
            raise ValueError(
                f"User ID {user_id} not found in the training matrix. "
                "Handle Cold Start separately."
            )

        # Resolve the integer row index for this user so we can index into
        # the numpy arrays directly (faster than pandas label-based lookup).
        user_idx = np.where(self.user_ids == user_id)[0][0]

        # --- Step 1: Collaborative Filtering Scores ---
        # Reconstruct the full predicted-rating vector for this user by
        # reversing the SVD factorisation, then add back the per-user mean
        # that was subtracted during demeaning.
        user_cf_raw = (
            np.dot(np.dot(self.U[user_idx, :], self.sigma), self.Vt)
            + self.user_ratings_mean[user_idx]
        )

        # --- Step 2: Content-Based Filtering Scores ---
        user_historical_ratings = self.user_item_matrix.iloc[user_idx].values

        # Build the user's taste profile by projecting their historical
        # ratings onto the item TF-IDF space.  Conceptually, this is a
        # weighted average of item feature vectors — items the user rated
        # highly pull the profile further in their semantic direction.
        user_profile = user_historical_ratings.dot(self.tfidf_matrix.toarray())

        # Cosine similarity between the user profile (a single vector) and
        # every item in the catalogue gives a content relevance score.
        user_cbf_raw = cosine_similarity(
            user_profile.reshape(1, -1), self.tfidf_matrix
        ).flatten()

        # --- Step 3: Score Normalisation ---
        # SVD reconstructions and cosine similarities live on completely
        # different numeric scales, so we cannot blend them raw.  Min-max
        # scaling maps each independently to [0, 1] before the weighted sum.
        scaler = MinMaxScaler()
        user_cf_scaled = scaler.fit_transform(
            user_cf_raw.reshape(-1, 1)
        ).flatten()
        user_cbf_scaled = scaler.fit_transform(
            user_cbf_raw.reshape(-1, 1)
        ).flatten()

        # --- Step 4: Hybrid Score Aggregation ---
        hybrid_scores = (
            (self.cf_weight * user_cf_scaled) +
            (self.cbf_weight * user_cbf_scaled)
        )

        # --- Step 5: Filter Out Already-Seen Items ---
        # Assigning -inf guarantees these items will always rank below any
        # unseen item, no matter how high their hybrid score would otherwise
        # be.  This is preferable to dropping them before sorting because it
        # avoids reindexing the arrays and keeps the code simple.
        interacted_mask = user_historical_ratings > 0
        hybrid_scores[interacted_mask] = -np.inf

        # --- Step 6: Retrieve Top-K Indices and Map to Item IDs ---
        # argsort gives ascending order; reversing with [::-1] gives
        # descending, and slicing to [:top_k] takes only what we need.
        top_k_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        recommended_item_ids = self.item_ids[top_k_indices]
        return recommended_item_ids.tolist()

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------
    def save_model(self, filepath: str) -> None:
        """
        Serialises the fully-trained recommender object to disk via pickle.

        The entire object — including all SVD matrices, the TF-IDF sparse
        matrix, and the fitted vectorizer — is written as a single binary
        file.  This file is the deployment artifact consumed by the API on
        startup.

        Args:
            filepath (str): Destination path for the ``.pkl`` file.  Parent
                directories are created automatically if they do not exist.

        Returns:
            None
        """
        logger.info(f"Saving model to {filepath}...")
        # Ensure the models/ directory exists before attempting to write,
        # which is not guaranteed in a fresh clone or CI environment.
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info("Model saved successfully.")

    @classmethod
    def load_model(cls, filepath: str) -> "HybridRecommender":
        """
        Deserialises a previously trained recommender from a pickle file.

        This is a class method rather than a standalone function so that it
        reads naturally as ``HybridRecommender.load_model(path)`` and remains
        associated with the class even if the module is refactored.

        Security note: pickle is not safe for untrusted files.  In
        production, only load artifacts from a trusted model registry
        (e.g. an internal S3 bucket with access controls).

        Args:
            filepath (str): Path to the ``.pkl`` file produced by
                ``save_model()``.

        Returns:
            HybridRecommender: A fully trained, ready-to-predict instance.

        Raises:
            FileNotFoundError: If the pickle file does not exist at
                ``filepath``.
        """
        logger.info(f"Loading model from {filepath}...")
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info("Model loaded successfully.")
        return model


# ---------------------------------------------------------------------------
# Execution Example
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Resolve artifact paths relative to the project root so this script can
    # be run from any working directory.
    base_dir = Path(__file__).resolve().parent.parent.parent
    matrix_path = base_dir / "data" / "processed" / "users_items_matrix.csv"
    metadata_path = base_dir / "data" / "processed" / "item_metadata.csv"
    model_path = base_dir / "models" / "hybrid_recommender.pkl"

    # Bias towards CF (0.7) — useful when interaction data is dense.
    # Lower cf_weight if the catalogue is large and text descriptions are rich.
    recommender = HybridRecommender(cf_weight=0.7, latent_factors=50)

    try:
        # Train on the ETL artifacts
        recommender.fit(str(matrix_path), str(metadata_path))

        # Smoke-test with the first user in the training matrix
        sample_user = recommender.user_ids[0]
        recommendations = recommender.predict(user_id=sample_user, top_k=5)
        logger.info(
            f"Top 5 Recommendations for User {sample_user}: {recommendations}"
        )

        # Persist the trained model so the API can load it without retraining
        recommender.save_model(str(model_path))

    except FileNotFoundError as e:
        logger.error(
            f"Missing data files. Run the ETL pipeline first. Details: {e}"
        )
