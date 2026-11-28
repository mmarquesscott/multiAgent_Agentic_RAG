import json
import re
from pathlib import Path


import json
import re
from pathlib import Path


class SemanticContextSelector:

    BPOR_SEMANTIC_COLUMN_MAPPING = {
        "clinical_condition": {
            "studybpor": {
                "idtrial",
                "trialidentifyingnumber",
                "condition",
                "category",
                "publictitle",
                "scientifictitle",
            }
        },
        "clinical_category": {
            "studybpor": {
                "idtrial",
                "trialidentifyingnumber",
                "category",
                "condition",
                "publictitle",
                "scientifictitle",
            }
        }
    }

    BPOR_TERMINOLOGY_RULES = [
        (
            "Database-derived terminology represents observed "
            "database values and classification relationships, "
            "not clinically validated equivalence."
        ),
        (
            "Preserve the specific condition requested by "
            "the user."
        ),
        (
            "An associated category is supporting retrieval "
            "context and must not automatically replace "
            "a specific clinical condition."
        ),
        (
            "Distinguish exact condition descriptions from "
            "broader category classifications."
        ),
        (
            "Preserve all observed category associations "
            "when a condition has multiple categories."
        ),
        (
            "Relationship frequencies represent observed "
            "study record counts, not clinical confidence "
            "scores or verified answer counts."
        ),
        (
            "Do not perform positive category expansion "
            "when allow_category_expansion is false."
        ),
        (
            "For negated expressions, preserve the original "
            "question and validate the scope of negation. "
            "Do not automatically translate negation into "
            "a SQL NOT LIKE predicate."
        ),
        (
            "Protected study titles and organisation names "
            "must not be interpreted automatically as "
            "clinical search concepts."
        ),
        (
            "Use condition, category and study titles as "
            "supporting evidence for clinical relevance."
        ),
        (
            "Distinguish candidate study records from "
            "contextually verified clinical matches."
        ),
    ]

    def __init__(self, semantic_layer_path):

        self.path = Path(semantic_layer_path)

        with self.path.open(
            "r", encoding="utf-8"
        ) as file:
            self.layer = json.load(file)
    # ---------------------------------------------------------
    # SQL identifier matching
    # ---------------------------------------------------------

    @staticmethod
    def _matches_sql(identifier, sql):

        if not identifier or not sql:
            return False

        return bool(
            re.search(
                rf"\b{re.escape(identifier)}\b",
                sql,
                re.IGNORECASE,
            )
        )

    # ---------------------------------------------------------
    # Exact phrase matching
    # ---------------------------------------------------------

    @staticmethod
    def _matches_phrase(phrase, text):

        if not phrase or not text:
            return False

        return bool(
            re.search(
                rf"(?<!\w){re.escape(str(phrase))}(?!\w)",
                str(text),
                flags=re.IGNORECASE,
            )
        )

    # ---------------------------------------------------------
    # Canonical concept matching
    # ---------------------------------------------------------

    @staticmethod
    def _matches_canonical(term, canonical_concepts):

        if not term:
            return False

        return any(
            str(term).strip().casefold()
            == str(concept).strip().casefold()
            for concept in canonical_concepts
        )

    # ---------------------------------------------------------
    # Retrieve semantic terms from a definition
    # ---------------------------------------------------------

    @staticmethod
    def _semantic_terms(definition):

        return [
            definition.get("canonical_term", ""),
            *definition.get("semantic_aliases", []),
        ]

    # ---------------------------------------------------------
    # Match a semantic definition against the question
    # and recognised canonical concepts
    # ---------------------------------------------------------

    def _matches_definition(
        self,
        definition,
        question,
        canonical_concepts,
        additional_terms=None,
    ):

        terms = [
            *self._semantic_terms(definition),
            *(additional_terms or []),
        ]

        return any(
            self._matches_phrase(term, question)
            or self._matches_canonical(
                term,
                canonical_concepts,
            )
            for term in terms
            if term
        )

    # ---------------------------------------------------------
    # Select relevant metrics
    # ---------------------------------------------------------

    def _select_metrics(
        self,
        table,
        question,
        canonical_concepts,
    ):

        selected_metrics = []

        for metric in table.get("metrics", []):

            metric_name = metric.get("name", "")

            readable_name = metric_name.replace("_", " ")

            if self._matches_definition(
                definition=metric,
                question=question,
                canonical_concepts=canonical_concepts,
                additional_terms=[
                    metric_name,
                    readable_name,
                ],
            ):

                selected_metrics.append(metric)

        return selected_metrics

    # ---------------------------------------------------------
    # Retrieve columns required by selected metrics
    # ---------------------------------------------------------

    @staticmethod
    def _required_metric_columns(metrics, table_name):

        required_columns = set()

        def add_column(column):

            if not isinstance(column, str) or not column:
                return

            if "." in column:

                source_table, column = column.rsplit(".", 1)

                if source_table.casefold() != table_name.casefold():
                    return

            required_columns.add(column.casefold())

        for metric in metrics:

            for column in metric.get("required_columns", []):
                add_column(column)

            # Include the metric's reporting date dimension.
            add_column(metric.get("date_dimension"))

            # Include columns referenced by validation rules.
            for rule in metric.get("validation_rules", []):

                rule_table = rule.get("table", table_name)

                if rule_table.casefold() == table_name.casefold():
                    add_column(rule.get("column"))

        return required_columns


    def _required_terminology_columns(
        self,
        table_name,
        bpor_terminology_matches
    ):

        required_columns = set()

        table_key = table_name.casefold()

        for match in bpor_terminology_matches:

            if match.get("source") != "BPoR":
                continue

            if match.get("protected", False):
                continue

            semantic_type = match.get("semantic_type")

            table_mapping = (
                self.BPOR_SEMANTIC_COLUMN_MAPPING.get(
                    semantic_type, {}
                )
            )

            required_columns.update(
                table_mapping.get(table_key, set())
            )

        return required_columns


    # ---------------------------------------------------------
    # Main semantic context retrieval method
    # ---------------------------------------------------------

    def get_context(
        self,
        question,
        sql_query="",
        canonical_concepts=None,
        bpor_terminology_matches=None,
    ):

        question = str(question or "")
        sql_query = str(sql_query or "")

        canonical_concepts = canonical_concepts or []

        # -----------------------------------------------------
        # Initialise BPoR terminology
        # -----------------------------------------------------

        database_name = str(
            self.layer.get("database", "")
        ).strip().casefold()

        is_bpor = database_name == "bpor"

        bpor_terminology_matches = (
            bpor_terminology_matches or []
        )

        if not is_bpor:
            bpor_terminology_matches = []
        else:
            bpor_terminology_matches = [
                match
                for match in bpor_terminology_matches
                if match.get("source") == "BPoR"
            ]

        # -----------------------------------------------------
        # Initialise selected semantic context
        # -----------------------------------------------------

        selected = {
            "database": self.layer.get("database"),
            "description": self.layer.get("description"),
            "canonical_concepts": canonical_concepts,
            "tables": [],
            "relationships": [],
        }

        # NEW: Include database-derived terminology
        # and its interpretation rules.

        if is_bpor and bpor_terminology_matches:

            selected["bpor_terminology_matches"] = (
                bpor_terminology_matches
            )

            selected["terminology_interpretation_rules"] = (
                self.BPOR_TERMINOLOGY_RULES
            )

        selected_tables = {}

        # -----------------------------------------------------
        # Select tables, metrics and columns
        # -----------------------------------------------------

        for table in self.layer.get("tables", []):

            table_name = table.get("table", "")

            if not table_name:
                continue

            # Select relevant metrics.

            selected_metrics = self._select_metrics(
                table=table,
                question=question,
                canonical_concepts=canonical_concepts,
            )

            # Table referenced in SQL.

            table_in_sql = self._matches_sql(
                table_name,
                sql_query,
            )

            # Explicit table name, alias or canonical concept.

            table_match = self._matches_definition(
                definition=table,
                question=question,
                canonical_concepts=canonical_concepts,
                additional_terms=[table_name],
            )

            # Column-level semantic matching.

            column_match = any(
                self._matches_definition(
                    definition=column,
                    question=question,
                    canonical_concepts=canonical_concepts,
                    additional_terms=[
                        column.get("name", "")
                    ],
                )
                for column in table.get("columns", [])
            )

            # NEW: Retrieve columns required by
            # database-derived terminology.

            terminology_columns = (
                self._required_terminology_columns(
                    table_name=table_name,
                    bpor_terminology_matches=(
                        bpor_terminology_matches
                    ),
                )
            )

            table_required_by_terminology = bool(
                terminology_columns
            )

            # Select the table if any selection
            # mechanism identifies it as relevant.

            if not (
                table_in_sql
                or table_match
                or column_match
                or selected_metrics
                or table_required_by_terminology
            ):
                continue

            required_columns = self._required_metric_columns(
                selected_metrics,
                table_name,
            )

            selected_table = {
                "table": table_name,
                "description": table.get("description", ""),
                "grain": table.get("grain", ""),
                "query_rules": table.get("query_rules", []),
                "query_guidance": table.get(
                    "query_guidance", ""
                ),
                "metrics": selected_metrics,
                "validation_rules": table.get(
                    "validation_rules", []
                ),
                "columns": [],
            }

            # -------------------------------------------------
            # Select relevant columns
            # -------------------------------------------------

            for column in table.get("columns", []):

                column_name = column.get("name", "")

                if not column_name:
                    continue

                used_in_sql = self._matches_sql(
                    column_name,
                    sql_query,
                )

                semantic_match = self._matches_definition(
                    definition=column,
                    question=question,
                    canonical_concepts=canonical_concepts,
                    additional_terms=[column_name],
                )

                required_by_metric = (
                    column_name.casefold()
                    in required_columns
                )

                # NEW: Terminology-driven column selection.

                required_by_terminology = (
                    column_name.casefold()
                    in terminology_columns
                )

                if (
                    used_in_sql
                    or semantic_match
                    or required_by_metric
                    or required_by_terminology
                ):

                    selected_table["columns"].append(column)

            selected_tables[
                table_name.casefold()
            ] = selected_table

        # -----------------------------------------------------
        # Include relationships between selected tables
        # -----------------------------------------------------

        for relationship in self.layer.get(
            "relationships", []
        ):

            from_table = str(
                relationship.get("from_table", "")
            ).casefold()

            to_table = str(
                relationship.get("to_table", "")
            ).casefold()

            if (
                from_table in selected_tables
                and to_table in selected_tables
            ):

                selected["relationships"].append(
                    relationship
                )

                # Include columns required for joins.

                for table_key, relationship_column in [
                    (
                        from_table,
                        relationship.get("from_column"),
                    ),
                    (
                        to_table,
                        relationship.get("to_column"),
                    ),
                ]:

                    if not relationship_column:
                        continue

                    source_table = next(
                        (
                            table
                            for table in self.layer.get(
                                "tables", []
                            )
                            if table.get("table", "").casefold()
                            == table_key
                        ),
                        None,
                    )

                    if source_table is None:
                        continue

                    selected_table = selected_tables[table_key]

                    existing_columns = {
                        column.get("name", "").casefold()
                        for column in selected_table["columns"]
                    }

                    for column in source_table.get("columns", []):

                        column_name = column.get("name", "")

                        if (
                            column_name.casefold()
                            == relationship_column.casefold()
                            and column_name.casefold()
                            not in existing_columns
                        ):

                            selected_table["columns"].append(
                                column
                            )

        # -----------------------------------------------------
        # Return selected semantic context
        # -----------------------------------------------------

        selected["tables"] = list(
            selected_tables.values()
        )

        return json.dumps(
            selected,
            indent=2,
            ensure_ascii=False,
            default=str,
        )