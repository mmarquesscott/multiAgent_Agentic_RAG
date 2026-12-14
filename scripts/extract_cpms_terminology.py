"""Generate CPMS controlled terminology from reference CSV exports (stdlib only)."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def normalise(value):
    return ' '.join(value.split()).casefold()


def load(path, child=False):
    required = {'Id', 'Name', 'Description', 'Active', 'SortOrder', 'RTSIdentifier'}
    if child:
        required.add('SpecialtyId')
    records = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns {required - set(reader.fieldnames or [])}')
        for line, row in enumerate(reader, 2):
            try:
                ident = int(row['Id'])
                name = row['Name'].strip()
                if ident in records or not name or row['Active'].strip() not in {'0', '1'}:
                    raise ValueError('duplicate ID, blank name or invalid Active flag')
                record = {'reference_id': ident, 'canonical_term': name,
                          'original_name': row['Name'], 'normalised_term': normalise(name),
                          'description': row['Description'], 'reference_active': row['Active'].strip() == '1',
                          'sort_order': row['SortOrder'], 'rts_identifier': row['RTSIdentifier'],
                          'domain': 'study_specialty', 'semantic_type': 'subspecialty' if child else 'specialty',
                          'source': 'CPMS RefSubSpecialty' if child else 'CPMS RefSpecialty'}
                if child:
                    record['parent_specialty_id'] = int(row['SpecialtyId'])
                records[ident] = record
            except (ValueError, TypeError, AttributeError) as e:
                raise ValueError(f'{path}:{line}: {e}') from e
    if not records:
        raise ValueError(f'{path}: empty reference table')
    return records


def build(specialty_path, subspecialty_path):
    specialties = load(specialty_path)
    subspecialties = load(subspecialty_path, True)
    index = defaultdict(list)
    parents = defaultdict(set)
    for record in specialties.values():
        index[record['normalised_term']].append({'semantic_type': 'specialty', 'reference_id': record['reference_id']})
    for record in subspecialties.values():
        parent = record['parent_specialty_id']
        if parent not in specialties:
            raise ValueError(f'Orphan subspecialty {record["reference_id"]}: parent {parent}')
        record['parent_specialty_name'] = specialties[parent]['canonical_term']
        record['relationship'] = 'classified_under'
        parents[record['normalised_term']].add(parent)
        index[record['normalised_term']].append({'semantic_type': 'subspecialty', 'reference_id': record['reference_id'], 'parent_specialty_id': parent})
    for record in subspecialties.values():
        record['ambiguous_parent_specialty'] = len(parents[record['normalised_term']]) > 1
    summary = {'specialty_records': len(specialties), 'subspecialty_records': len(subspecialties),
               'active_specialties': sum(r['reference_active'] for r in specialties.values()),
               'active_subspecialties': sum(r['reference_active'] for r in subspecialties.values()),
               'distinct_normalised_subspecialty_names': len(parents),
               'multi_parent_subspecialty_names': sum(len(p) > 1 for p in parents.values()),
               'cross_level_names': sum(len({r['semantic_type'] for r in matches}) > 1 for matches in index.values()),
               'distinct_normalised_terms': len(index),
               'parent_specialties_represented': len({r['parent_specialty_id'] for r in subspecialties.values()}),
               'duplicate_ids_within_source': 0, 'orphan_subspecialties': 0,
               'database_mapping_verified': False}
    summary['inactive_specialties'] = len(specialties) - summary['active_specialties']
    summary['inactive_subspecialties'] = len(subspecialties) - summary['active_subspecialties']
    return {'database': 'CPMS', 'terminology_type': 'reference_data_derived',
            'relationship_semantics': 'Reference classification, not synonymy or clinical equivalence',
            'normalisation': 'Whitespace collapse and Unicode casefold for lookup only',
            'sources': [{'filename': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in (specialty_path, subspecialty_path)],
            'summary': summary, 'specialties': list(specialties.values()), 'subspecialties': list(subspecialties.values()),
            'term_index': dict(sorted(index.items())),
            'multi_parent_terms': {k: sorted(v) for k, v in sorted(parents.items()) if len(v) > 1}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--specialties', type=Path, required=True)
    parser.add_argument('--subspecialties', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/terminology/cpms_clinical_terminology.json'))
    args = parser.parse_args()
    data = build(args.specialties, args.subspecialties)
    report = args.output.with_name(args.output.stem + '_summary.json')
    if len({p.resolve() for p in (args.specialties, args.subspecialties, args.output, report)}) != 4:
        parser.error('Input and output paths must be distinct')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, value in [(args.output, data), (report, {'sources': data['sources'], **data['summary'], 'multi_parent_terms': data['multi_parent_terms']})]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data['summary'], indent=2))
    print(f'Terminology: {args.output}\nReport: {report}')


if __name__ == '__main__':
    main()
