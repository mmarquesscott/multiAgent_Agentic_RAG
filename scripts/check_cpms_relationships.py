
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "CPMS.db"

tables = [
    "StudyCPMS",
    "StudyICD",
    "StudySite",
    "ResearchActivity"
]

with sqlite3.connect(DB_PATH) as conn:
    for table in tables:
        print(f"\nTABLE: {table}")
        columns = conn.execute(
            f'PRAGMA table_info("{table}")'
        ).fetchall()

        for column in columns:
            print(
                f"{column[1]:35} "
                f"{column[2]:12} "
                f"Primary Key: {bool(column[5])}"
            )
