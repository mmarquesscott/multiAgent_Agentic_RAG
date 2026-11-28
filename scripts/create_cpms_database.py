
import sqlite3
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DB_PATH = DATA_DIR / "CPMS.db"

CSV_TABLES = {
    "StudyCPMS": DATA_DIR / "CPMS_Study.csv",
    "StudyICD": DATA_DIR / "CPMS_StudyICD.csv",
    "StudySite": DATA_DIR / "CPMS_StudySites.csv",
    "ResearchActivity": DATA_DIR / "CPMS_ResearchActivities.csv",
}


def create_database():
    # Validate files before modifying the database
    missing_files = [
        str(path)
        for path in CSV_TABLES.values()
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing CSV files: {missing_files}"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:

        for table_name, csv_path in CSV_TABLES.items():

            print(f"\nImporting {csv_path.name}...")

            df = pd.read_csv(
                csv_path,
                low_memory=False
            )

            print(f"Rows: {len(df)}")
            print(f"Columns: {len(df.columns)}")

            # Replace the table if it already exists
            df.to_sql(
                name=table_name,
                con=conn,
                if_exists="replace",
                index=False,
                chunksize=1000
            )

            print(f"Created table: {table_name}")

        conn.commit()

    print(f"\nDatabase created: {DB_PATH}")


if __name__ == "__main__":
    create_database()
