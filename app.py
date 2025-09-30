import streamlit as st
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# -----------------------------
# 1. Load FAISS index and job data
# -----------------------------
index = faiss.read_index("faiss_jobs.index")

with open("job_data.pkl", "rb") as f:
    df = pickle.load(f)

# Normalize column names (safe handling)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# -----------------------------
# 2. Streamlit UI
# -----------------------------
st.title("Job Search Application")
st.write("Enter a query to find matching job postings.")

query = st.text_input("Search Query", "Python Developer in Indore under 20000")
top_k = st.slider("Number of Results to Display", 1, 20, 5)

# Load sentence transformer model (only once)
model = SentenceTransformer("multi-qa-mpnet-base-dot-v1")

# -----------------------------
# 3. Search Function
# -----------------------------
def search_jobs(query, top_k):
    if not query.strip():
        return df.head(0)

    # Encode query into vector
    query_embedding = model.encode([query]).astype("float32")

    # FAISS search
    distances, indices = index.search(query_embedding, top_k)

    # Convert distances to similarity (safe scaling)
    similarity_scores = 1 / (1 + np.abs(distances[0]))

    # Add similarity to results
    top_jobs = df.iloc[indices[0]].copy()
    top_jobs["similarity_score"] = similarity_scores.round(3)

    # Display columns
    display_columns = [
        "job_id",
        "company_id",
        "company_name",
        "job_title",
        "job_key_skills",
        "job_city",
        "avg_salary",
        "job_created_at",
        "similarity_score",   # 👈 add here
    ]
    display_columns = [col for col in display_columns if col in top_jobs.columns]

    return top_jobs[display_columns].reset_index(drop=True)


# -----------------------------
# 4. Run search & display results
# -----------------------------
if query:
    results = search_jobs(query, top_k)
    st.subheader(f"Top {top_k} Results for '{query}':")
    st.dataframe(results)
