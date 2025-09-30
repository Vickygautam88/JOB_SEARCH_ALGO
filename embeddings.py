from sentence_transformers import SentenceTransformer
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# Load model globally (only once)
model = SentenceTransformer("multi-qa-mpnet-base-dot-v1")


def generate_job_embeddings(df):
    """
    Generate embeddings for jobs using title, skills, location, salary, and created_at.
    job_id is kept separately for mapping back to the DB.
    """
    texts = []
    ids = []   # keep job_id for mapping

    for _, row in df.iterrows():
        text = (
            f"Job at {row['company_name']}: "
            f"{row['job_title']} requiring skills {row['job_key_skills']} "
            f"in {row['job_city']}, average salary {row['avg_salary']}, "
            f"job created at {row['job_created_at']}"
        )
        texts.append(text)
        ids.append(row['job_id'])   # keep job_id separate, not in embedding

    # Encode all texts at once
    embeddings = model.encode(texts, show_progress_bar=True)

    return ids, np.array(embeddings).astype("float32")
