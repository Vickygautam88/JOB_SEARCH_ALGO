from db import fetch_all_jobs
from embeddings import generate_job_embeddings
from faiss_index import create_or_update_job_index
import pickle
import pandas as pd
import time

# -----------------------------
# Set refresh interval (seconds)
# -----------------------------
refresh_interval = 60 

while True:
    print("⏳ Checking for new jobs...")

    # 1. Fetch all jobs from MySQL
    df_all = fetch_all_jobs()

    # 2. Load existing job data
    try:
        with open("job_data.pkl", "rb") as f:
            df_old = pickle.load(f)
        old_ids = set(df_old["job_id"].tolist())
    except FileNotFoundError:
        df_old = None
        old_ids = set()

    # 3. Filter only new jobs
    df_new = df_all[~df_all["job_id"].isin(old_ids)]

    if df_new.empty:
        print("No new jobs found. Waiting...")
        time.sleep(refresh_interval)
        continue

    print(f"🔎 Found {len(df_new)} new job(s). Generating embeddings...")

    # 4. Generate embeddings (now returns job_ids, embeddings)
    job_ids, embeddings = generate_job_embeddings(df_new)

    # 5. Update FAISS index (send all three)
    create_or_update_job_index(embeddings, job_ids)

    # 6. Update job_data.pkl (cache all jobs)
    if df_old is not None:
        df_updated = pd.concat([df_old, df_new]).drop_duplicates(subset="job_id")
    else:
        df_updated = df_new

    with open("job_data.pkl", "wb") as f:
        pickle.dump(df_updated, f)

    print("✅ FAISS index, and job data updated successfully! Waiting for next check...")
    time.sleep(refresh_interval)
