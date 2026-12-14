
import json
from pathlib import Path
from collections import Counter


class JSONObject(list):
    pass


def validate_json(path):

    duplicate_keys = []

    def inspect(node, location="$"):

        if isinstance(node, JSONObject):

            counts = Counter(key for key, value in node)

            name = next(
                (value for key, value in node if key == "name"),
                None
            )

            for key, count in counts.items():

                if count > 1:
                    duplicate_keys.append({
                        "location": location,
                        "name": name,
                        "key": key,
                        "count": count,
                        "values": [
                            value for k, value in node
                            if k == key
                        ]
                    })

            for key, value in node:
                inspect(value, f"{location}.{key}")

        elif isinstance(node, list):

            for index, value in enumerate(node):
                inspect(value, f"{location}[{index}]")

    print(f"\n=== {path.name} ===")

    try:

        with path.open("r", encoding="utf-8") as file:
            data = json.load(
                file,
                object_pairs_hook=JSONObject
            )

    except (json.JSONDecodeError, OSError) as error:
        print(f"Validation failed: {error}")
        return False

    print("JSON syntax: VALID")

    inspect(data)

    if duplicate_keys:

        for item in duplicate_keys:

            print("\n--- DUPLICATE KEY ---")
            print(f"Location: {item['location']}")
            print(f"Object name: {item['name']}")
            print(f"Key: {item['key']}")
            print(f"Occurrences: {item['count']}")

            for index, value in enumerate(item["values"], 1):
                print(f"Value {index}: {value}")

        print(f"\nDuplicate key groups: {len(duplicate_keys)}")
        print("Validation: FAILED")

        return False

    print("Duplicate keys: 0")
    print("Validation: PASSED")

    return True


def main():

    directory = Path("data/semantic_layers")
    files = sorted(directory.glob("*.json"))

    if not files:
        raise SystemExit("No semantic layer files found.")

    results = [
        validate_json(path)
        for path in files
    ]

    print("\n=== FINAL VALIDATION ===")
    print(f"Files checked: {len(results)}")
    print(f"Passed: {sum(results)}")
    print(f"Failed: {len(results) - sum(results)}")

    if not all(results):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
