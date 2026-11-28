
import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = Path(__file__).resolve().parent.parent


DATABASES = {
    "CPMS": {
        "db_path": BASE_DIR / "data" / "CPMS.db",
        "tables": {
            # Main study tables
            "Study": "CPMS_DB_Study_data_dictionary.json",
            "StudyOrganisation": "CPMS_DB_StudyOrganisation_data_dictionary.json",
            "StudyParticipantActivity": "CPMS_DB_StudyParticipantActivity_data_dictionary.json",
            "StudySiteActivity": "CPMS_DB_StudySiteActivity_data_dictionary.json",
            "StudySiteActivityLPMS": "CPMS_DB_StudySiteActivityLPMS_data_dictionary.json",
            "StudySpecialty": "CPMS_DB_StudySpecialty_data_dictionary.json",
            "StudySpecialtySubspecialty": "CPMS_DB_StudySpecialtySubspecialty_data_dictionary.json",
            "StudyTrustSite": "CPMS_DB_StudyTrustSite_data_dictionary.json",

            # Reference tables
            "RefActivityType": "CPMS_DB_RefActivityType_data_dictionary.json",
            "RefOrganisation": "CPMS_DB_RefOrganisation_data_dictionary.json",
            "RefParticipantStatus": "CPMS_DB_RefParticipantStatus_data_dictionary.json",
            "RefParticipantType": "CPMS_DB_RefParticipantType_data_dictionary.json",
            "RefResearchCategory": "CPMS_DB_RefResearchCategory_data_dictionary.json",
            "RefCommercialStudyType": "CPMS_DB_RefCommercialStudyType_data_dictionary.json",
            "RefOrgRoleMapping": "CPMS_DB_RefOrgRoleMapping_data_dictionary.json",
            "RefSite": "CPMS_DB_RefSite_data_dictionary.json",
            "RefSpecialty": "CPMS_DB_RefSpecialty_data_dictionary.json",

            
            # System reference tables
            "SysRefActityUploadStatus": "CPMS_DB_SysRefActityUploadStatus_data_dictionary.json",
            "SysRefApplicable": "CPMS_DB_SysRefApplicable_data_dictionary.json",
            "SysRefCommercialParticipationDegree": "CPMS_DB_SysRefCommercialParticipationDegree_data_dictionary.json",
            "SysRefDurationMetric": "CPMS_DB_SysRefDurationMetric_data_dictionary.json",
            "SysRefEligibilityRoute": "CPMS_DB_SysRefEligibilityRoute_data_dictionary.json",
            "SysRefEligibilityStatus": "CPMS_DB_SysRefEligibilityStatus_data_dictionary.json",
            "SysRefFeasibilityStatus": "CPMS_DB_SysRefFeasibilityStatus_data_dictionary.json",
            "SysRefGeographicalScope": "CPMS_DB_SysRefGeographicalScope_data_dictionary.json",
            "SysRefGovernanceRoute": "CPMS_DB_SysRefGovernanceRoute_data_dictionary.json",
            "SysRefInterventionDescription": "CPMS_DB_SysRefInterventionDescription_data_dictionary.json",
            "SysRefNotEligibleReason": "CPMS_DB_SysRefNotEligibleReason_data_dictionary.json",
            "SysRefNotFeasibleReason": "CPMS_DB_SysRefNotFeasibleReason_data_dictionary.json",
            "SysRefRAConfirmationStatus": "CPMS_DB_SysRefRAConfirmationStatus_data_dictionary.json",
            "SysRefStudyRecordStatus": "CPMS_DB_SysRefStudyRecordStatus_data_dictionary.json",
            "SysRefStudyRecruitmentUploadNotRequiredReason": "CPMS_DB_SysRefStudyRecruitmentUploadNotRequiredReason_data_dictionary.json",
            "SysRefStudyRoute": "CPMS_DB_SysRefStudyRoute_data_dictionary.json",
            "SysRefStudySubmissionRoute": "CPMS_DB_SysRefStudySubmissionRoute_data_dictionary.json",
            "SysRefTargetGender": "CPMS_DB_SysRefTargetGender_data_dictionary.json",
            "SysRefUkCountry": "CPMS_DB_SysRefUkCountry_data_dictionary.json",
            "SysRefStudyDesign": "CPMS_DB_SysRefStudyDesign_data_dictionary.json",
            "SysRefResearchAssessment": "CPMS_DB_SysRefResearchAssessment_data_dictionary.json",
            "SysRefClosureReview": "CPMS_DB_SysRefClosureReview_data_dictionary.json",
            "SysRefNonConfirmationStatus": "CPMS_DB_SysRefNonConfirmationStatus_data_dictionary.json",
            "SysRefNonSelectionReason": "CPMS_DB_SysRefNonSelectionReason_data_dictionary.json",
            "SysRefRecruitmentCategory": "CPMS_DB_SysRefRecruitmentCategory.json",
            "SysRefResearchActivityUploadMethod": "CPMS_DB_SysRefResearchActivityUploadMethod_data_dictionary.json",
            "SysRefSiteActivityType": "CPMS_DB_SysRefSiteActivityType_data_dictionary.json",
            "SysRefSiteRoute": "CPMS_DB_SysRefSiteRoute_data_dictionary.json",
            "SysRefStudyDesignType": "CPMS_DB_SysRefStudyDesignType_data_dictionary.json",
            "SysRefStudySiteSource": "CPMS_DB_SysRefStudySiteSource_data_dictionary.json",
            "SysRefStudySiteStatus": "CPMS_DB_SysRefStudySiteStatus_data_dictionary.json",
            "SysRefStudySiteStatusSource": "CPMS_DB_SysRefStudySiteStatusSource_data_dictionary.json"
        },
    },

    "BPoR": {
        "db_path": BASE_DIR / "data" / "BPoR.db",
        "tables": {
            "studyBPoR": "BPoR_data_dictionary.json",
        },
    },
}




DICTIONARY_DIR = BASE_DIR / "data" / "data_dictionaries"
OUTPUT_DIR = BASE_DIR / "data" / "semantic_layers"


def load_dictionary(filename):
    path = DICTIONARY_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dictionary not found: {path}"
        )

    print(f"Loading dictionary: {path.name}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in {path.name}\n"
            f"Line: {e.lineno}\n"
            f"Column: {e.colno}\n"
            f"Error: {e.msg}"
        ) from e


def get_table_schema(conn, table_name):
    # Confirm the table exists before querying its schema
    exists = conn.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table_name,),
    ).fetchone()

    if not exists:
        raise ValueError(f"Table not found: {table_name}")

    escaped_name = table_name.replace('"', '""')

    return conn.execute(
        f'PRAGMA table_info("{escaped_name}")'
    ).fetchall()


def build_table_semantics(conn, table_name, dictionary_filename):
    dictionary = load_dictionary(dictionary_filename)

    if dictionary.get("table") != table_name:
        raise ValueError(
            f"Dictionary table mismatch: expected {table_name}, "
            f"found {dictionary.get('table')}"
        )

    schema_columns = get_table_schema(conn, table_name)

    documented_columns = {
        col["name"]: col
        for col in dictionary.get("columns", [])
    }

    actual_names = {col["name"] for col in schema_columns}

    unknown_columns = set(documented_columns) - actual_names

    if unknown_columns:
        raise ValueError(
            f"Columns documented but absent from {table_name}: "
            f"{sorted(unknown_columns)}"
        )

    primary_keys = dictionary.get("primary_key", [])
    foreign_keys = dictionary.get("foreign_keys", [])

    if isinstance(primary_keys, str):
        primary_keys = [primary_keys]

    if not isinstance(primary_keys, list):
        raise ValueError(
            f"{table_name}: primary_key must be a list"
        )

    if not isinstance(foreign_keys, list):
        raise ValueError(
            f"{table_name}: foreign_keys must be a list"
        )

    missing_primary_keys = set(primary_keys) - actual_names

    if missing_primary_keys:
        raise ValueError(
            f"{table_name}: primary keys absent from SQLite: "
            f"{sorted(missing_primary_keys)}"
        )

    for fk in foreign_keys:
        if not isinstance(fk, dict):
            raise ValueError(
                f"{table_name}: invalid foreign key definition"
            )

        required = (
            "column",
            "references_table",
            "references_column"
        )

        if any(not fk.get(field) for field in required):
            raise ValueError(
                f"{table_name}: foreign key missing required fields: {fk}"
            )

        if fk["column"] not in actual_names:
            raise ValueError(
                f"{table_name}: foreign key column "
                f"{fk['column']} does not exist"
            )

    columns = []

    for col in schema_columns:
        name = col["name"]
        metadata = documented_columns.get(name, {})

        pk_position = col["pk"]

        if not pk_position and name in primary_keys:
            pk_position = primary_keys.index(name) + 1

        columns.append({
            "name": name,
            "data_type": col["type"],
            "description": metadata.get("description", ""),
            "example_values": metadata.get("example_values", []),
            "query_guidance": metadata.get("query_guidance", ""),
            "semantic_aliases": metadata.get("semantic_aliases", []),
            "nullable": not bool(col["notnull"] or pk_position),
            "primary_key_position": pk_position,
        })

    return {
        "table": table_name,
        "description": dictionary.get("description", ""),
        "grain": dictionary.get("grain", ""),
        "primary_key": primary_keys,
        "foreign_keys": foreign_keys,
        "columns": columns,
    }


def collect_relationships(table_semantics):
    """Collect foreign keys from all table dictionaries."""

    relationships = []

    if isinstance(table_semantics, dict):
        tables = list(table_semantics.values())
    else:
        tables = table_semantics

    table_columns = {
        table["table"]: {
            col["name"]
            for col in table["columns"]
        }
        for table in tables
    }

    for table in tables:
        table_name = table["table"]

        for fk in table.get("foreign_keys", []):
            target_table = fk["references_table"]
            target_column = fk["references_column"]

            if target_table not in table_columns:
                raise ValueError(
                    f"{table_name}: referenced table "
                    f"{target_table} not found"
                )

            if target_column not in table_columns[target_table]:
                raise ValueError(
                    f"{table_name}: referenced column "
                    f"{target_table}.{target_column} not found"
                )

            relationships.append({
                "from_table": table_name,
                "from_column": fk["column"],
                "to_table": target_table,
                "to_column": target_column,
                "relationship_type": fk.get(
                    "relationship_type", ""
                ),
                "description": fk.get("description", ""),
            })

    return relationships


def generate_semantic_layer(database_name, config):
    db_path = config["db_path"]

    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    # Read-only connection avoids accidentally creating a new database
    conn = sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    conn.row_factory = sqlite3.Row

    try:
        tables = [
            build_table_semantics(conn, table_name, filename)
            for table_name, filename in config["tables"].items()
        ]

        relationships = []

        # Discover declared SQLite foreign keys
        for table_name in config["tables"]:
            escaped_name = table_name.replace('"', '""')

            fk_rows = conn.execute(
                f'PRAGMA foreign_key_list("{escaped_name}")'
            ).fetchall()

            for fk in fk_rows:
                relationships.append({
                    "from_table": table_name,
                    "from_column": fk["from"],
                    "to_table": fk["table"],
                    "to_column": fk["to"],
                    "foreign_key_id": fk["id"],
                    "sequence": fk["seq"],
                })

        # Collect relationships from the table data dictionaries
        dictionary_relationships = collect_relationships(tables)

        # Add relationships manually defined in the separate JSON file
        logical_relationships = load_relationships(database_name)

        # Combine both sources, avoiding duplicate join definitions
        existing_keys = {
            (
                r["from_table"],
                r["from_column"],
                r["to_table"],
                r["to_column"]
            )
            for r in relationships
        }

        for relationship in dictionary_relationships + logical_relationships:
            key = (
                relationship["from_table"],
                relationship["from_column"],
                relationship["to_table"],
                relationship["to_column"]
            )

            if key not in existing_keys:
                relationships.append(relationship)
                existing_keys.add(key)

        return {
            "database": database_name,
            "description": (
                f"Semantic layer for the {database_name} database"
            ),
            "tables": tables,
            "relationships": relationships,
        }

    finally:
        conn.close()

def load_relationships(database_name):
    path = (
        PROJECT_ROOT
        / "data"
        / "data_dictionaries"
        / f"{database_name}_relationships.json"
    )

    if not path.exists():
        print(f"No relationships defined for {database_name}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data.get("relationships", [])

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for database_name, config in DATABASES.items():
        print(f"Generating semantic layer for {database_name}...")

        semantic_layer = generate_semantic_layer(
            database_name, config
        )

        output_path = (
            OUTPUT_DIR / f"{database_name.lower()}_semantic_layer.json"
        )

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                semantic_layer,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"Saved: {output_path}")
        print(f"Tables: {len(semantic_layer['tables'])}")
        print(f"Foreign key entries: {len(semantic_layer['relationships'])}")


if __name__ == "__main__":
    main()
