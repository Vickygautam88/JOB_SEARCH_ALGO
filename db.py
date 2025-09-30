

import mysql.connector
import pandas as pd

def fetch_all_jobs():
    """Fetch all jobs from the MySQL database"""
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Ram@1234",   # ⚠️ replace with your actual password
        database="fresh_db"
    )
    cursor = conn.cursor()

    # Fetch all records from jobs table
    cursor.execute("""
        SELECT
            job_id, company_id,
            company_name, job_title, job_key_skills,
            job_education, job_minimum_salary, job_maximum_salary,
            job_city, job_created_at
        FROM jobs
    """)
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    # ✅ Proper column names as a list
    df = pd.DataFrame(rows, columns=[
        "job_id", "company_id", "company_name", "job_title", "job_key_skills",
        "job_education", "job_minimum_salary", "job_maximum_salary",
        "job_city", "job_created_at"
    ])

    df["avg_salary"] = (df["job_minimum_salary"] + df["job_maximum_salary"]) / 2
    return df


