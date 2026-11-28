
import sqlite3

DB_PATH = "./data/CPMS.db"

CHILD_TABLES = [
    "StudyICD",
    "StudySite",
    "ResearchActivity"
]

with sqlite3.connect(DB_PATH) as conn:

    for table in CHILD_TABLES:

        result = conn.execute(f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT c.StudyID) AS distinct_studies,
                SUM(
                    CASE WHEN c.StudyID IS NULL
                    THEN 1 ELSE 0 END
                ) AS null_ids,
                SUM(
                    CASE
                        WHEN c.StudyID IS NOT NULL
                         AND s.studyId IS NULL
                        THEN 1 ELSE 0
                    END
                ) AS unmatched_rows
            FROM "{table}" AS c
            LEFT JOIN StudyCPMS AS s
                ON c.StudyID = s.studyId
        """).fetchone()

        print(f"\nTable: {table}")
        print(f"Total rows: {result[0]}")
        print(f"Distinct study IDs: {result[1]}")
        print(f"NULL study IDs: {result[2]}")
        print(f"Unmatched rows: {result[3]}")
