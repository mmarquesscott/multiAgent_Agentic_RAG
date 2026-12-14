
import json
import shutil
from pathlib import Path
from datetime import datetime
from copy import deepcopy


BASE = Path("data/semantic_layers")

ACTIVE = BASE / "bpor_semantic_layer.json"
ENRICHED = BASE / "bpor_semantic_layer_enriched.json"

SECTIONS = [
    "business_rules",
    "query_rules",
    "validation_rules"
]


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


active = load_json(ACTIVE)
enriched = load_json(ENRICHED)

merged = deepcopy(active)

added_groups = []
preserved_groups = []
different_groups = []
added_rules = 0

print("=== BPOR SEMANTIC RULE MERGE ===")

for section in SECTIONS:

    print(f"\nSECTION: {section}")

    target_groups = merged.setdefault(section, {})
    source_groups = enriched.get(section, {})

    if not isinstance(target_groups, dict):
        raise TypeError(
            f"{section}: active structure must be a dictionary"
        )

    if not isinstance(source_groups, dict):
        raise TypeError(
            f"{section}: enriched structure must be a dictionary"
        )

    for name, definition in source_groups.items():

        if name in target_groups:

            preserved_groups.append((section, name))

            if target_groups[name] != definition:
                different_groups.append((section, name))
                print(f"  PRESERVED WITH DIFFERENCES: {name}")
            else:
                print(f"  PRESERVED: {name}")

            continue

        target_groups[name] = deepcopy(definition)

        if isinstance(definition, dict):
            count = len(definition.get("rules", []))
        elif isinstance(definition, list):
            count = len(definition)
        else:
            raise TypeError(
                f"Invalid rule group: {section}.{name}"
            )

        added_groups.append((section, name))
        added_rules += count

        print(f"  ADDED: {name} ({count} rules)")


# Confirm that existing non-rule content is unchanged.

original_non_rules = {
    key: value
    for key, value in active.items()
    if key not in SECTIONS
}

merged_non_rules = {
    key: value
    for key, value in merged.items()
    if key not in SECTIONS
}

assert original_non_rules == merged_non_rules, (
    "Non-rule semantic content was modified."
)


# Confirm that existing rule groups are unchanged.

for section in SECTIONS:

    for name, definition in active.get(section, {}).items():

        assert merged[section][name] == definition, (
            f"Existing rule group modified: {section}.{name}"
        )


# Create a backup outside the semantic layer directory.

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_dir = BASE / "backups"
backup_dir.mkdir(exist_ok=True)

backup = backup_dir / (
    f"bpor_semantic_layer_{timestamp}.json"
)

shutil.copy2(ACTIVE, backup)


# Save through a temporary file.

temporary = ACTIVE.with_suffix(".json.tmp")

with temporary.open("w", encoding="utf-8") as f:

    json.dump(
        merged,
        f,
        indent=2,
        ensure_ascii=False
    )

    f.write("\n")

# Verify that the generated JSON can be loaded.

load_json(temporary)

temporary.replace(ACTIVE)


# Final summary.

all_groups = set()
total_rules = 0

print("\n=== FINAL RULE COVERAGE ===")

for section in SECTIONS:

    groups = merged.get(section, {})
    section_total = 0

    for name, definition in groups.items():

        all_groups.add(name)

        if isinstance(definition, dict):
            section_total += len(definition.get("rules", []))
        elif isinstance(definition, list):
            section_total += len(definition)

    total_rules += section_total

    print(f"{section}: {section_total} rules")


print("\n=== MERGE SUMMARY ===")

print("Added group entries:", len(added_groups))
print("Preserved group entries:", len(preserved_groups))
print("Added rules:", added_rules)
print("Unique rule groups:", len(all_groups))
print("Total rules:", total_rules)
print("Existing non-rule content preserved: True")
print("Existing rule groups preserved: True")

if different_groups:

    print("\n=== EXISTING GROUPS WITH DIFFERENCES ===")

    for section, name in different_groups:
        print(f"{section}.{name}")

    print("Existing definitions were preserved.")

print("\nBackup:", backup)
print("Updated file:", ACTIVE)
print("\nMerge completed successfully.")
