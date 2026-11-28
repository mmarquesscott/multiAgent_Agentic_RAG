"""Extract observed BPoR category-condition relationships (read-only)."""
import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def normalise(value):
    return str(value).strip().lower() if value is not None else ''


def extract(database, output_dir):
    database = Path(database).resolve()
    output_dir = Path(output_dir)
    if not database.is_file():
        raise FileNotFoundError(f'Database not found: {database}')
    pairs = defaultdict(int)
    categories = defaultdict(int)
    condition_categories = defaultdict(set)
    total = invalid_category = missing_condition = 0
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as conn:
        for raw_category, raw_condition in conn.execute(
            'SELECT category, condition FROM studyBPoR'
        ):
            total += 1
            category = normalise(raw_category)
            condition = normalise(raw_condition)
            if category in ('', 'categoriser_blank'):
                invalid_category += 1
                continue
            categories[category] += 1
            if not condition:
                missing_condition += 1
                continue
            pairs[category, condition] += 1
            condition_categories[condition].add(category)
    rows = [dict(category=c, condition=t, study_count=n)
            for (c, t), n in sorted(pairs.items(), key=lambda x: (x[0][0], -x[1], x[0][1]))]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['category']].append(dict(term=row['condition'], relationship='classified_under', study_count=row['study_count']))
    summary = dict(total_study_records=total, excluded_invalid_category_records=invalid_category,
                   excluded_missing_condition_records=missing_condition,
                   valid_categories=len(categories), distinct_conditions=len(condition_categories),
                   distinct_relationships=len(rows), included_study_records=sum(pairs.values()),
                   conditions_with_multiple_categories=sum(len(c)>1 for c in condition_categories.values()))
    resource = dict(source='BPoR', table='studyBPoR', terminology_type='database_derived',
                    relationship_semantics='Observed classification, not synonymy or clinical equivalence',
                    normalisation='Python strip and lower; full condition descriptions preserved',
                    summary=summary,
                    categories=[dict(canonical_term=c, domain='clinical', semantic_type='clinical_category',
                                     study_count=categories[c], distinct_conditions=len(grouped[c]),
                                     associated_conditions=grouped[c]) for c in sorted(categories)])
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / 'bpor_terminology.json'
    csv_path = output_dir / 'bpor_category_conditions.csv'
    json_path.write_text(json.dumps(resource, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['category', 'condition', 'study_count'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f'JSON: {json_path}\nCSV: {csv_path}')
    return resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=PROJECT_ROOT / 'data' / 'BPoR.db')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'data' / 'terminology')
    args = parser.parse_args()
    extract(args.database, args.output_dir)


if __name__ == '__main__':
    main()
