"""
AstraRec Streamlit Dashboard
=============================
Interactive UI for exploring personalised recommendations produced by the
AstraRec Hybrid Recommender.  The dashboard communicates exclusively through
the FastAPI service (``src/api/main.py``) — it never reads the CSVs or the
model directly.  This keeps the UI layer cleanly decoupled from the data and
model layers.

Layout overview
---------------
Sidebar
    User selection dropdown (populated from ``/users``) and a Top-K slider.

Main panel – Section 1: User History
    Category distribution bar chart and a table of the user's top-rated
    items, rendered from ``/user/{id}/history``.

Main panel – Section 2: Hybrid Recommendations
    On-demand recommendation table triggered by a button.  The IDs returned
    by ``/recommend`` are enriched with catalogue metadata via ``/items/batch``
    before being displayed.

Prerequisites
-------------
The FastAPI service must be running on ``http://localhost:8000`` before
launching this dashboard.  Start it with::

    uvicorn src.api.main:app --reload
"""

import streamlit as st
import requests
import plotly.express as px
import pandas as pd

# Page config must be the first Streamlit call in the script; placing it
# anywhere else will raise a StreamlitAPIException.
st.set_page_config(page_title="AstraRec Dashboard", page_icon="✨", layout="wide")

# The API base URL is set as a module-level constant so it can be changed in
# one place (or overridden via an environment variable in a future iteration).
API_URL = "http://localhost:8000"


# ---------------------------------------------------------------------------
# Data Fetching Helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def get_users() -> list[int]:
    """
    Fetches the list of valid user IDs from the API and caches the result.

    This list is used to populate the sidebar dropdown, ensuring the user
    can only select IDs that exist in the training data.  Without this
    constraint every selection could trigger a cold-start 404 error.

    The result is cached for 5 minutes (``ttl=300``) to avoid hitting the
    API on every Streamlit rerun (which happens on any widget interaction).
    A 5-minute window is a reasonable trade-off: stale user lists are
    unlikely to cause visible issues, and the API is not designed for
    high-frequency polling.

    Returns:
        list[int]: Ordered list of user IDs from the interaction matrix.
            Returns an empty list if the API is unreachable or returns a
            non-200 status, which prevents the UI from crashing silently.
    """
    response = requests.get(f"{API_URL}/users")
    return response.json().get("users", []) if response.status_code == 200 else []


# Fetch the user list once on load; Streamlit's caching ensures repeated
# reruns (triggered by widget interactions) do not make redundant API calls.
valid_user_ids = get_users()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("✨ AstraRec")

# The selectbox is seeded with the API-validated user list, so every option
# is guaranteed to be known to the recommendation model.
selected_user_id = st.sidebar.selectbox(
    "Select a User ID:", options=valid_user_ids, index=0
)

# Top-K is bounded to 20 in the UI even though the API supports up to 50,
# because displaying 50 items in a table is not useful for exploration.
num_recommendations = st.sidebar.slider("Top K", 1, 20, 5)


# ---------------------------------------------------------------------------
# Section 1: User History & Preferences
# ---------------------------------------------------------------------------
st.header("📊 User History & Preferences")

history_res = requests.get(f"{API_URL}/user/{selected_user_id}/history")

if history_res.status_code == 200 and history_res.json().get("history"):
    history_data = history_res.json()["history"]

    # Convert to a DataFrame purely for display convenience — no
    # transformations are applied here that could not be done server-side.
    history_df = pd.DataFrame(history_data)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Category Distribution")
        # A simple bar chart of category counts gives the viewer an instant
        # feel for the user's dominant interests — useful for sanity-checking
        # that the recommendations are topically coherent.
        fig = px.bar(
            history_df['category'].value_counts().reset_index(),
            x='category',
            y='count',
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Recently Interacted Items")
        # Sort by rating_score descending so the items the user engaged with
        # most strongly appear at the top, giving a quick snapshot of their
        # strongest preferences.
        st.dataframe(
            history_df.sort_values(by='rating_score', ascending=False).head(5)
        )

else:
    # A missing or empty history indicates a cold-start user — someone who
    # has not yet produced enough interactions for the collaborative filter
    # to work with.  The recommendations section will still function but
    # will lean more heavily on the content-based component.
    st.info("Cold-start scenario. No history found.")


# ---------------------------------------------------------------------------
# Section 2: Hybrid Recommendations
# ---------------------------------------------------------------------------
st.header("🎯 Hybrid Recommendations")

if st.button("Generate Recommendations"):
    with st.spinner("Running Matrix Factorization & TF-IDF scoring..."):

        # Fetch the ranked list of recommended item IDs from the inference engine.
        rec_res = requests.get(
            f"{API_URL}/recommend/{selected_user_id}?top_k={num_recommendations}"
        )

        if rec_res.status_code == 200:
            rec_item_ids = rec_res.json().get("recommendations", [])

            # Enrich the bare IDs with catalogue metadata (item_metadata.csv).
            # Using a dedicated batch endpoint keeps this to a single HTTP
            # round-trip rather than one request per recommended item.
            batch_res = requests.post(f"{API_URL}/items/batch", json=rec_item_ids)

            if batch_res.status_code == 200:
                rec_items = batch_res.json().get("items", [])
                rec_df = pd.DataFrame(rec_items)

                st.success(
                    f"Top {num_recommendations} items generated successfully in real-time."
                )

                # Display only the columns that are meaningful to an end-user.
                # Internal fields like normalised scores are intentionally
                # omitted from the UI to keep the table clean.
                st.dataframe(
                    rec_df[['item_id', 'category', 'description']],
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.error("Failed to fetch metadata for recommended items.")

        else:
            # Surface the raw API error message so developers can quickly
            # diagnose issues (e.g. cold-start user, model not loaded).
            st.error(f"Error fetching recommendations: {rec_res.text}")
