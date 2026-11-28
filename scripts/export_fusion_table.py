
import json
import csv
from pathlib import Path

INPUT_FILE = Path("./data/fusion_results.json")
OUTPUT_FILE = Path("./data/fusion_table.csv")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    data = json.load(f)

rows = []

for experiment in data:
    for question in experiment["questions"]:

        top_candidates = question["top_candidates"]
        top = top_candidates[0] if top_candidates else {}

        rows.append({
            "question_id": question["question_id"],
            "alpha": experiment["alpha"],
            "beta": experiment["beta"],
            "top_chunk_id": top.get("chunk_id"),
            "fusion_score": top.get("fusion_score"),
            "relevance": top.get("relevance")
        })

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "question_id",
            "alpha",
            "beta",
            "top_chunk_id",
            "fusion_score",
            "relevance"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {OUTPUT_FILE}")
