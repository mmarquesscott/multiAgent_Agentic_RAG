
import csv
import json
import sqlite3
import time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    ROOT / "data/evaluation/sql_ablation_benchmark_bpor_routing_final.json"
)

OUTPUT = ROOT / "data/evaluation/sql_ground_truth_validation"

DATABASE_FILES = {
    "CPMS": "CPMS_RAG.db",
    "BPOR": "BPoR_RAG.db"
}


def find_database(filename):
    matches = list((ROOT / "data").rglob(filename))

    if len(matches) != 1:
        raise ValueError(
            f"Expected one database named {filename}. "
            f"Found: {matches}"
        )

    return matches[0]


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    benchmark = json.loads(
        BENCHMARK.read_text(encoding="utf-8-sig")
    )

    results = []

    for database, domain in benchmark["domains"].items():

        database = database.upper()

        db_path = find_database(
            DATABASE_FILES[database]
        )

        print(f"\n=== {database} ===")
        print(f"Database: {db_path}")

        connection = sqlite3.connect(
            db_path.resolve().as_uri() + "?mode=ro",
            uri=True
        )

        try:
            connection.execute("PRAGMA query_only = ON")

            for question in domain["questions"]:

                question_id = question["id"]
                sql = question["ground_truth_sql"]

                start = time.perf_counter()

                record = {
                    "database": database,
                    "question_id": question_id,
                    "difficulty": question["difficulty"],
                    "question": question["question"],
                    "ground_truth_sql": sql,
                    "status": "",
                    "row_count": 0,
                    "columns": [],
                    "results": [],
                    "execution_time": 0,
                    "error": ""
                }

                try:
                    cursor = connection.execute(sql)

                    rows = cursor.fetchall()

                    record["columns"] = [
                        column[0]
                        for column in cursor.description
                    ]

                    record["results"] = rows
                    record["row_count"] = len(rows)

                    record["status"] = (
                        "SUCCESS" if rows else "EMPTY"
                    )

                except Exception as error:
                    record["status"] = "FAILED"
                    record["error"] = str(error)

                record["execution_time"] = round(
                    time.perf_counter() - start, 4
                )

                results.append(record)

                print(
                    f"{question_id} | "
                    f"{record['status']} | "
                    f"Rows: {record['row_count']} | "
                    f"{record['execution_time']}s"
                )

                if record["error"]:
                    print(f"Error: {record['error']}")

        finally:
            connection.close()

    json_path = OUTPUT / "ground_truth_results.json"

    json_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    csv_path = OUTPUT / "ground_truth_summary.csv"

    fields = [
        "database",
        "question_id",
        "difficulty",
        "question",
        "status",
        "row_count",
        "execution_time",
        "error"
    ]

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n=== VALIDATION SUMMARY ===")

    for database in DATABASE_FILES:

        subset = [
            r for r in results
            if r["database"] == database
        ]

        counts = Counter(
            r["status"] for r in subset
        )

        print(f"\n{database}")
        print(f"Total questions: {len(subset)}")
        print(f"Successful: {counts['SUCCESS']}")
        print(f"Empty results: {counts['EMPTY']}")
        print(f"Failed: {counts['FAILED']}")

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
