import json

with open("data/semantic_layers/cpms_semantic_layer.json",
          encoding="utf-8") as file:
    semantic_layer = json.load(file)

total_columns = 0

for table in semantic_layer["tables"]:

    table_name = table["table"]
    column_count = len(table["columns"])

    total_columns += column_count

    print(f"{table_name}: {column_count} columns")

print(f"\nTotal tables: {len(semantic_layer['tables'])}")
print(f"Total columns: {total_columns}")


tables = semantic_layer["tables"]
concepts = semantic_layer.get("business_concepts", [])

columns = [
    column
    for table in tables
    for column in table["columns"]
]

print("Tables:", len(tables))

print("Columns:", len(columns))

print("Business concepts:", len(concepts))

print("Column semantic aliases:",
      sum(len(c.get("semantic_aliases", []))
          for c in columns))

print("Business concept semantic aliases:",
      sum(len(c.get("semantic_aliases", []))
          for c in concepts))

print("Business rules:",
      sum(len(c.get("business_rules", []))
          for c in concepts))

print("Table query rules:",
      sum(len(t.get("query_rules", []))
          for t in tables))

print("Column query guidance definitions:",
      sum(bool(c.get("query_guidance"))
          for c in columns))

print("Described columns:",
      sum(bool(c.get("description"))
          for c in columns))


#--- 
# Count BPOR categores and terms

import json

with open("data/terminology/bpor_terminology.json",
          encoding="utf-8") as file:
    terminology = json.load(file)

categories = terminology["categories"]

total_categories = len(categories)

total_conditions = sum(
    len(category["associated_conditions"])
    for category in categories
)

unique_conditions = {
    condition["term"].strip().lower()
    for category in categories
    for condition in category["associated_conditions"]
}

print("Total categories:", total_categories)
print("Total condition entries:", total_conditions)
print("Unique condition terms:", len(unique_conditions))
print("Total categories and unique conditions:",
      total_categories + len(unique_conditions))