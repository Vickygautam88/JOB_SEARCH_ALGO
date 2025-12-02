from datetime import datetime
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import faiss
import pickle
import uvicorn
import numpy as np
from sentence_transformers import SentenceTransformer
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
import threading
from incremental_pipeline import incremental_main
from contextlib import asynccontextmanager

df = None
index = None
lock = threading.Lock()

FAISS_INDEX_PATH = "faiss_index.bin"
JOB_DATA_PATH = "job_data.pkl"


def reload_data():
    global index, df

    with lock:
        print("\n🔁 Reloading FAISS index + job data...")

        if not os.path.exists(FAISS_INDEX_PATH):
            print("⚠ FAISS index not found, skipping reload.")
            index = None
            return

        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            print("📌 FAISS index loaded.")
        except Exception as e:
            print(f"❌ Error: {e}")
            index = None
            return

        if not os.path.exists(JOB_DATA_PATH):
            print("⚠ Job data file missing.")
            df = None
            return

        try:
            with open(JOB_DATA_PATH, "rb") as f:
                df = pickle.load(f)
            print("📌 Job data loaded.")
        except Exception as e:
            print(f"❌ Error loading job data: {e}")
            df = None
            return

        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

        if "average_salary" not in df.columns:
            df["average_salary"] = (df["job_minimum_salary"] + df["job_maximum_salary"]) / 2

        print("✅ Reload complete!")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 API startup...")

    # --- Startup ---
    reload_data()
    incremental_main()

    # Start scheduler
    global scheduler
    scheduler = BackgroundScheduler()
    scheduler.add_job(reload_data, "interval", minutes=30)  # your interval
    scheduler.start()
    print("⏱ Scheduler started.")

    yield

    # --- Shutdown ---
    print("🛑 API shutdown...")
    scheduler.shutdown()
    print("⏱ Scheduler stopped.")


app = FastAPI(
    lifespan=lifespan,
    title="Job Search API",
    description="Semantic job search using FAISS",
    version="1.0",
)

FAISS_INDEX_PATH = "faiss_jobs.index"
JOB_DATA_PATH = "job_data.pkl"

lock = threading.Lock()

# -----------------------------
# LOAD SENTENCE TRANSFORMER MODEL
# -----------------------------
print("📌 Loading embedding model...")
model = SentenceTransformer("multi-qa-mpnet-base-dot-v1")   # same model used for creating embeddings
print("✅ Model loaded!")




# -------- Scheduler (every 10 minutes) --------
scheduler = BackgroundScheduler()
scheduler.add_job(reload_data, "interval", minutes=60)
scheduler.add_job(incremental_main, "interval", minutes=60)
scheduler.start()

# -----------------------------
# Pydantic Request Model
# -----------------------------
class SearchRequest(BaseModel):
    query: str
    location: str | None = None
    top_k: int = 5
    salary_filter: str | None = None
    value_1: int | None = None
    value_2: int | None = None

# -----------------------------
# SEARCH FUNCTION
# -----------------------------
def search_jobs(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Embed query
    query_emb = model.encode([request.query]).astype("float32")

    with lock:
        search_pool = min(300, len(df))
        distances, indices = index.search(query_emb, search_pool)

        scores = 1 / (1 + np.abs(distances[0]))

        results = df.iloc[indices[0]].copy()
        results["similarity_score"] = scores

    # Filter by location
    if request.location:
        loc = request.location.lower().strip()
        results = results[results["job_city"].str.lower().str.strip() == loc]

    # Salary filter
    if request.salary_filter:
        f = request.salary_filter.lower()
        if f == "under" and request.value_1:
            results = results[results["average_salary"] < request.value_1]
        elif f == "above" and request.value_1:
            results = results[results["average_salary"] > request.value_1]
        elif f == "between" and request.value_1 and request.value_2:
            results = results[
                (results["average_salary"] >= request.value_1) &
                (results["average_salary"] <= request.value_2)
            ]

    # Filter poor matches
    results = results[results["similarity_score"] > 0.020]

    # Sort & limit
    results = results.sort_values(by="similarity_score", ascending=False).head(request.top_k)

    return results.to_dict(orient="records")

# -----------------------------
# ENDPOINTS
# -----------------------------
@app.post("/search_jobs")
def search_jobs_endpoint(request: SearchRequest):
    return {"count": len(search_jobs(request)), "results": search_jobs(request)}

@app.get("/get_job/{job_id}")
def get_job_by_id(job_id: int):
    with lock:
        job = df[df["job_id"] == job_id]

    if job.empty:
        raise HTTPException(status_code=404, detail="Job not found.")

    return job.to_dict(orient="records")[0]

@app.get("/")
def home():
    return {"message": "Welcome to the Job Search API"}

if __name__=="__main__":
    uvicorn.run("api:app",port=5001,reload=True)