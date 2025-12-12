import numpy as np
from sentence_transformers import SentenceTransformer
import pandas as pd

# Load your FAISS index and job data once globally
import faiss
import pickle

index = faiss.read_index("faiss_jobs.index")
with open("job_data.pkl", "rb") as f:
    df = pickle.load(f)

# Normalize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Load sentence transformer model once
model = SentenceTransformer("multi-qa-mpnet-base-dot-v1")


def search_jobs(request):
    """
    Perform semantic search on jobs using FAISS with optional filters.
    
    request: object containing
        query: str
        location: str | None
        top_k: int
        salary_filter: str | None ("Under", "Above", "Between")
        value_1: int | None
        value_2: int | None
    """
    query = request.query.strip()
    location = (request.location or "").strip()
    top_k = request.top_k or 5
    salary_filter = request.salary_filter
    value_1 = request.value_1 or 0
    value_2 = request.value_2 or 0

    # 1️⃣ Early exit if query empty
    if not query:
        return []

    # 2️⃣ Encode query
    query_emb = model.encode([query]).astype("float32")

    # 3️⃣ Search in FAISS
    search_pool = min(100, len(df))  # search top 100 for efficiency
    distances, indices = index.search(query_emb, search_pool)

    # 4️⃣ Compute similarity scores
    similarity_scores = 1 / (1 + np.abs(distances[0]))

    # 5️⃣ Fetch results from DataFrame
    results = df.iloc[indices[0]].copy()
    results["similarity_score"] = similarity_scores.round(3)

    # 6️⃣ Apply location filter
    if location:
        results = results[results["job_city"].str.lower().str.strip() == location.lower()]

    # 7️⃣ Apply salary filter
    if salary_filter == "Under":
        results = results[results["average_salary"] < value_1]
    elif salary_filter == "Above":
        results = results[results["average_salary"] > value_1]
    elif salary_filter == "Between":
        results = results[
            (results["average_salary"] >= value_1) & (results["average_salary"] <= value_2)
        ]

    # 8️⃣ Apply minimum similarity threshold
    results = results[results["similarity_score"] > 0.01]  # adjust threshold if needed

    # 9️⃣ Limit to top_k
    results = results.sort_values(by="similarity_score", ascending=False).head(top_k)

    # 1️⃣0️⃣ Return JSON-friendly list
    results_json = results[[
        "job_id", "company_id", "company_name", 
        "job_title", "job_key_skills", "job_city", 
        "average_salary", "similarity_score"
    ]].to_dict(orient="records")

    return results_json
