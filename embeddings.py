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
            f"{row['job_title']} at {row['company_name']} "
            f"in {row['job_city']}. "
            f"Required skills: {row['job_key_skills']}. "
            f"Average salary: {row['average_salary']}. "
        )

        texts.append(text)
        ids.append(row["job_id"])


    embeddings = model.encode(texts, show_progress_bar=True)
    return ids, np.array(embeddings).astype("float32") 
