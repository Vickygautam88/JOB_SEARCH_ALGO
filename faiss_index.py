# ===================================================================================
import faiss
import pickle
import os
import numpy as np
 
 
def create_or_update_job_index(embeddings, job_ids):
    """
    Create or update FAISS index with job embeddings and ID mapping.
    """
    index_file = "faiss_jobs.index"
    mapping_file = "job_mapping.pkl"
 
    dim = embeddings.shape[1]
 
    # --- Load or create FAISS index ---
    if os.path.exists(index_file):
        index = faiss.read_index(index_file)
        if index.d != dim:
            raise ValueError(
                f"Embedding dimension mismatch: index={index.d}, new={dim}"
            )
    else:
        index = faiss.IndexFlatL2(dim)
 
    # --- Load or create ID mapping ---
    if os.path.exists(mapping_file):
        with open(mapping_file, "rb") as f:
            id_mapping = pickle.load(f)
    else:
        id_mapping = []
 
    # --- Add only new jobs ---
    new_embeddings = []
    new_ids = []
    existing_ids = set(id_mapping)
 
    for job_id, emb in zip(job_ids, embeddings):
        if job_id not in existing_ids:  # avoid duplicates
            new_ids.append(job_id)
            new_embeddings.append(emb)
 
    if new_embeddings:
        index.add(np.array(new_embeddings).astype("float32"))
        id_mapping.extend(new_ids)
 
        # Save updated files
        faiss.write_index(index, index_file)
        with open(mapping_file, "wb") as f:
            pickle.dump(id_mapping, f)
 
        print(f"✅ Added {len(new_ids)} new jobs to FAISS index")
    else:
        print("ℹ️ No new jobs to add")
 
    print(f"📊 Total indexed jobs: {len(id_mapping)}")