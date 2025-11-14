import mysql.connector
import pandas as pd

def fetch_all_jobs():
    """Fetch all jobs from the MySQL database"""
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Ram@1234",   # ⚠️ replace with your actual password
        database="upgraded_jobs_db"
    )
    cursor = conn.cursor()

    # Fetch all records from jobs table
    cursor.execute("""
        SELECT
            job_id, company_id,
            company_name, job_title, job_key_skills,
            job_minimum_salary, job_maximum_salary,
            job_city
        FROM jobs
    """)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    # ✅ Proper column names as a list
    df = pd.DataFrame(
    rows,
    columns=[
        "job_id", "company_id", "company_name", "job_title",
        "job_key_skills", "job_minimum_salary", "job_maximum_salary",
        "job_city"
    ]
)

    # 1. Remove rows where job_id is NULL
    df = df[df["job_id"].notna()]

    # 2. Replace NULL values in non-numeric columns → "Unknown"
    string_columns = ["company_id", "company_name", "job_title", "job_key_skills", "job_city"]

# Replace both NaN and "" (empty strings)
    df[string_columns] = df[string_columns].replace("", "Not mentioned").fillna("Not mentioned")
    
    df["job_minimum_salary"] = (
        df["job_minimum_salary"]
        .astype(str)
        .str.replace(r"[^0-9]", "", regex=True)
        .replace("", 0)
        .astype(float)
    )

    df["job_maximum_salary"] = (
        df["job_maximum_salary"]
        .astype(str)
        .str.replace(r"[^0-9]", "", regex=True)
        .replace("", 0)
        .astype(float)
    )
# 3. Compute average salary safely
    df["average_salary"] = (df["job_minimum_salary"] + df["job_maximum_salary"]) / 2

    return df
df = fetch_all_jobs()
print(df.info())