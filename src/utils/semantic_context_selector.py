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

    # Candidate retrieval only: a match does not establish rule applicability.
    RULE_GROUP_PATTERNS = {
        "sample_size": r"sample size|recruitment target|target sample|plannedSampleSize|ukSampleSize|targetSampleSize|sampleSize\w*",
        "recruitment_status": r"recruiting|recruitment status|open to recruitment|accepting participants|completed|stopped|status",
        "study_type": r"interventional|observational|study type|studyType|studyDesign|designType|registry|expanded access",
        "clinical_phase": r"\bphase\b|early_phase1",
        "participant_eligibility": r"eligib|inclusion|exclusion|\bage\b|years old|female|male|women|men|healthy volunteers|participants(?:Sex|AgeRange|MinAge|MaxAge|Type|InclusionCriteria|ExclusionCriteria)",
        "clinical_classification": r"condition|categor|diagnos|publicTitle|scientificTitle",
        "recruitment_geography": r"\b(?:UK|United Kingdom|England|Scotland|Wales|Northern Ireland|country|countries|international)\b|countriesOfRecruitment",
        "funding_and_sponsorship": r"fund(?:ed|er|ing)|sponsor|NIHR|studyFundedBy|studySponsoredBy",
        "temporal_interpretation": r"\b(?:date|year|month|quarter|duration|started|ended|between|during|since|before|after)\b|20\d{2}|trialStartDate|trialEndDate|firstEnrollmentDate|recruitmentEndDate|lastUpdatedDate|dateAssigned",
        "publications_and_results": r"publication|result|protocol|DOI|PubMed",
        "study_identification": r"\b(?:study|studies|trial|trials|identifier|identifiers)\b|idtrial|trialIdentifyingNumber",
        "source_systems": r"source|registry|ISRCTN|CT\.gov|ClinicalTrials\.gov|CPMS",
    }

    INTENT_GROUPS = {
        "uk_sample_size": {"sample_size"}, "overall_sample_size": {"sample_size"},
        "sample_size_scope": {"sample_size"}, "recruitment_status": {"recruitment_status"},
        "recruitment_geography": {"recruitment_geography"}, "clinical_phase": {"clinical_phase"},
        "participant_eligibility": {"participant_eligibility"}, "clinical_discovery": {"clinical_classification"},
        "temporal_analysis": {"temporal_interpretation"},
        "aggregate_count": {"study_identification"}, "record_list": {"study_identification"},
    }
    CPMS_INTENT_METRICS = {
        "activity_record_count": {"total_participant_activity_records"},
        "unique_study_count_with_activity": {"unique_studies_with_activity"},
        "unique_site_count_with_activity": {"unique_sites_with_activity"},
        "historical_status_record_count": {"historical_status_record_count"},
        "historical_unique_study_count": {"historical_unique_study_count"},
        "historical_recruiting_study_count": {"historical_recruiting_study_count"},
        "participant_recruitment": {"participant_recruitment_count"},
        "approved_activity": {"approved_participant_activity_records"},
    }
    CPMS_INTENT_COLUMNS = {
        "activity_record_count": {"StudyParticipantActivity": {"Id", "ActivityDate"}},
        "unique_study_count_with_activity": {"StudyParticipantActivity": {"StudyId", "ActivityDate"}},
        "unique_site_count_with_activity": {"StudyParticipantActivity": {"SiteName", "ActivityDate"}},
        "historical_status_record_count": {"StudyStatusHistory": {"Id", "StudyId", "StatusId", "StudyStatus", "StatusStartDate", "StatusEndDate"}},
        "historical_unique_study_count": {"StudyStatusHistory": {"StudyId", "StatusId", "StudyStatus", "StatusStartDate", "StatusEndDate"}},
        "historical_recruiting_study_count": {"StudyStatusHistory": {"StudyId", "StatusId", "StudyStatus", "StatusStartDate", "StatusEndDate"}},
        "current_study_status": {"Study": {"Id", "StudyStatus", "StudyStatusStartDate"}},
        "managing_specialty": {"StudySpecialty": {"StudyId", "Specialty", "IsManagingSpecialty"}},
        "specialty_filter": {"StudySpecialty": {"StudyId", "Specialty"}},
        "approved_activity": {"StudyParticipantActivity": {"StudyId", "ActivityUploadStatus"}},
        "participant_recruitment": {"StudyParticipantActivity": {"StudyId", "ActivityDate"}},
        "historical_study_status": {"StudyStatusHistory": {"StudyId", "StudyStatus", "StatusId", "StatusStartDate", "StatusEndDate"}},
        "portfolio_membership": {"Study": {"Id", "IsIncludedInNIHRPortfolio"}},
    }
    BPOR_INTENT_COLUMNS = {
        "uk_sample_size": {"ukSampleSize", "sampleSizeUnit", "sampleSizeQualifier"},
        "overall_sample_size": {"plannedSampleSize", "sampleSizeUnit", "sampleSizeQualifier"},
        "sample_size_scope": {"ukSampleSize", "plannedSampleSize", "sampleSizeUnit", "sampleSizeQualifier"},
        "recruitment_status": {"status"}, "recruitment_geography": {"countriesOfRecruitment"},
        "clinical_phase": {"phase"}, "participant_eligibility": {"participantsSex", "participantsMinAge", "participantsMaxAge", "participantsInclusionCriteria", "participantsExclusionCriteria", "participantsAgeRange", "participantsType"},
        "clinical_discovery": {"condition", "category", "publicTitle", "scientificTitle"},
        "aggregate_count": {"idtrial"}, "record_list": {"idtrial", "trialIdentifyingNumber", "publicTitle"},
    }

    @staticmethod
    def is_applicable(rule, question_intents):
        """Evaluate conditional rules using three-valued intent logic.

        Legacy nonempty lists retain their original closed-world behaviour.
        Structured contexts are incomplete unless explicitly marked complete.
        """
        def names(value):
            if not isinstance(value, (list, tuple, set)) or any(
                not isinstance(x, str) or not x.strip() for x in value
            ):
                return None
            return set(value)

        if isinstance(question_intents, dict):
            groups = [names(question_intents.get(key, [])) for key in (
                "confirmed_intents", "negated_intents", "ambiguous_intents",
                "conflicting_intents", "candidate_intents")]
            valid = all(group is not None for group in groups)
            confirmed, negated, ambiguous, conflicting, candidates = (
                group or set() for group in groups)
            complete = question_intents.get("intent_context_complete") is True
        else:
            confirmed = names(question_intents or [])
            valid = confirmed is not None
            confirmed = confirmed or set()
            negated = ambiguous = conflicting = candidates = set()
            complete = bool(confirmed)

        def state(intent):
            if not valid or not isinstance(intent, str) or not intent.strip():
                return None
            if intent in conflicting or intent in ambiguous or (
                intent in confirmed and intent in negated):
                return None
            if intent in negated:
                return False
            if intent in confirmed:
                return True
            if intent in candidates:
                return None
            if isinstance(question_intents, dict):
                scope = question_intents.get("aggregation_grain_context")
                allowed = {"activity_record_count", "unique_study_count_with_activity",
                           "unique_site_count_with_activity"}
                if isinstance(scope, dict) and scope.get("resolved") is True:
                    requested = names(scope.get("requested_grains"))
                    excluded = names(scope.get("excluded_grains"))
                    if (requested and excluded is not None
                            and requested | excluded == allowed
                            and not requested & excluded
                            and requested == confirmed & allowed
                            and not excluded & (confirmed | candidates | ambiguous | conflicting)
                            and not requested & (negated | ambiguous | conflicting)):
                        if intent in excluded:
                            return False
            return False if complete else None

        def any_state(values):
            values = names(values)
            if not values:
                return None
            states = [state(value) for value in values]
            if True in states:
                return True
            return None if None in states else False

        def all_state(values):
            values = names(values)
            if not values:
                return None
            states = [state(value) for value in values]
            if False in states:
                return False
            return None if None in states else True

        checks = []
        applies_to = rule.get("applies_to", [])
        if applies_to:
            checks.append(any_state(applies_to))
        conditions = rule.get("applies_when")
        if conditions is not None:
            if not isinstance(conditions, dict) or not conditions or (
                set(conditions) - {"intent", "any_intent", "all_intents"}):
                return None
            if "intent" in conditions:
                checks.append(state(conditions["intent"]))
            if "any_intent" in conditions:
                checks.append(any_state(conditions["any_intent"]))
            if "all_intents" in conditions:
                checks.append(all_state(conditions["all_intents"]))
        if False in checks:
            return False
        return None if None in checks else True

    def _select_rule_groups(self, question, sql_query, canonical_concepts,
                            terminology_matches, intent_groups=()):
        # Keep grouped rules separate from the legacy flat validation_rules
        # contract until SQLSemanticValidator supports grouped rules.
        text = " ".join([question, sql_query, *map(str, canonical_concepts)])
        groups = {}
        available = set()
        matched = set()
        for section in ("business_rules", "query_rules", "validation_rules"):
            source = self.layer.get(section, {})
            if isinstance(source, list):
                if source:
                    groups[section] = {"ungrouped": {"rules": source}}
                    available.add("ungrouped")
                    matched.add("ungrouped")
                continue
            if not isinstance(source, dict):
                continue
            for name, definition in source.items():
                available.add(name)
                pattern = self.RULE_GROUP_PATTERNS.get(name)
                # Unknown group names are retained rather than silently lost.
                relevant = (name in intent_groups or pattern is None or re.search(pattern, text, re.I)
                            or (name == "clinical_classification" and any(
                                not m.get("protected", False) and
                                m.get("semantic_type") in {"clinical_condition", "clinical_category"}
                                for m in terminology_matches)))
                if relevant:
                    groups.setdefault(section, {})[name] = definition
                    matched.add(name)
        return groups, sorted(available), sorted(matched)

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
        intent_context=None,
        cpms_terminology_matches=None,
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

        metrics_by_table = {}
        dependency_columns = {}
        candidate_join_requirements = []

        def add_dependency(table_name, column):
            if not isinstance(column, str) or not column.strip():
                return
            if "." in column:
                table_name, column = column.rsplit(".", 1)
            if table_name:
                dependency_columns.setdefault(
                    table_name.casefold(), set()
                ).add(column.casefold())

        # Candidate selection is deliberately independent of positive applicability.
        context = intent_context if isinstance(intent_context, dict) else {}
        supplied_db = str(context.get("database", "")).casefold().removesuffix("_rag")
        if supplied_db and supplied_db != database_name.removesuffix("_rag"):
            raise ValueError("Intent context database does not match semantic layer")
        candidates = set()
        for key in ("candidate_intents", "confirmed_intents", "negated_intents", "ambiguous_intents", "conflicting_intents"):
            values = context.get(key, [])
            if isinstance(values, (list, tuple, set)):
                candidates.update(x for x in values if isinstance(x, str))
        intent_groups = set()
        intent_columns = {}
        intent_metrics = set()
        for intent in sorted(candidates):
            if is_bpor:
                intent_groups.update(self.INTENT_GROUPS.get(intent, set()))
                mapping = {"studyBPoR": self.BPOR_INTENT_COLUMNS.get(intent, set())}
            else:
                mapping = self.CPMS_INTENT_COLUMNS.get(intent, {})
                intent_metrics.update(self.CPMS_INTENT_METRICS.get(intent, set()))
            for target, columns in mapping.items():
                for column in columns:
                    add_dependency(target, column)
                    intent_columns.setdefault(target, set()).add(column)
        # CPMS terminology is candidate evidence, not a confirmed SQL predicate.
        if database_name.removesuffix("_rag") == "cpms":
            matches = [m for m in (cpms_terminology_matches or [])
                       if isinstance(m, dict) and m.get("source") == "CPMS"
                       and m.get("semantic_type") in {"specialty", "subspecialty"}]
            if matches:
                selected["cpms_terminology_matches"] = matches
                selected["cpms_terminology_interpretation_rules"] = [
                    "Reference matches are candidate evidence, not verified clinical equivalence.",
                    "Do not automatically expand a subspecialty to its parent or choose among ambiguous matches.",
                    "Protected or negated matches must not become automatic positive predicates.",
                    "Reference activity is distinct from study assignment activity and managing assignment.",
                ]
            relevant = [m for m in matches if m.get("protected") is False
                        and m.get("negated") is False]
            scope = context.get("specialty_assignment_context")
            if relevant or candidates.intersection({"specialty_filter", "managing_specialty"}):
                for column in ("Id", "StudyId", "SpecialtyId", "Specialty", "Active", "IsManagingSpecialty"):
                    add_dependency("StudySpecialty", column)
                add_dependency("Study", "Id")
                if any(m["semantic_type"] == "subspecialty" for m in relevant):
                    for column in ("StudyId", "StudySpecilatyId", "SpecialtyId", "SubSpecialtyId", "Subspecialty"):
                        add_dependency("StudySubSpecialty", column)
                scope = scope if isinstance(scope, dict) else {}
                name = scope.get("scope")
                value = {"managing_only": 1, "non_managing_only": 0}.get(name)
                expected = None if value is None else {"table": "StudySpecialty", "column": "IsManagingSpecialty", "operator": "=", "value": value}
                valid = (name in {"unrestricted", "managing_only", "non_managing_only"}
                         and scope.get("resolved") is True
                         and scope.get("required_filter") == expected
                         and scope.get("prohibit_assignment_filter") is (name == "unrestricted"))
                if not valid:
                    name, expected = "unresolved", None
                selected["specialty_assignment_context"] = {
                    "scope": name, "resolved": valid, "required_filter": expected,
                    "prohibit_assignment_filter": True if name == "unrestricted" else (None if name == "unresolved" else False),
                    "query_guidance": {
                        "unrestricted": "Do not introduce an IsManagingSpecialty predicate.",
                        "managing_only": "Require IsManagingSpecialty = 1 on the relevant specialty assignment.",
                        "non_managing_only": "Require IsManagingSpecialty = 0 on the relevant specialty assignment.",
                        "unresolved": "Do not assume an assignment predicate; preserve ambiguity and seek clarification when necessary.",
                    }[name],
                }
        if database_name.removesuffix("_rag") == "cpms" and re.search(
            r"\b(?:site names?|SiteName)\b", question, re.I
        ):
            add_dependency("StudyParticipantActivity", "SiteName")
        for table in self.layer.get("tables", []):
            name = table.get("table", "")
            metrics = self._select_metrics(table, question, canonical_concepts)
            for metric in table.get("metrics", []):
                if metric.get("name") in intent_metrics and metric not in metrics:
                    metrics.append(metric)
            metrics_by_table[name.casefold()] = metrics
            for metric in metrics:
                for join in metric.get("join_requirements", []):
                    if not isinstance(join, dict):
                        continue
                    applicability = self.is_applicable(join, intent_context)
                    # Keep even non-applicable joins as candidate context.
                    candidate_join_requirements.append({
                        "metric": metric.get("name"),
                        "table": name,
                        "applicability": ("unconditional" if not (join.get("applies_when") or join.get("applies_to")) else {True: "applicable", False: "not_applicable", None: "unknown"}[applicability]),
                        "requirement": join,
                    })
                    add_dependency(join.get("from_table", name), join.get("from_column"))
                    add_dependency(join.get("to_table", name), join.get("to_column"))
                    for column in join.get("required_columns", []):
                        add_dependency(join.get("to_table", name), column)
                for rule in metric.get("validation_rules", []):
                    target = str(rule.get("table", name)).casefold()
                    column = rule.get("column")
                    if isinstance(column, str) and column and target != name.casefold():
                        # Conditional rules are candidate dependencies only.
                        dependency_columns.setdefault(target, set()).add(column.casefold())
                for column in [*metric.get("required_columns", []), metric.get("date_dimension")]:
                    if isinstance(column, str) and "." in column:
                        target, field = column.rsplit(".", 1)
                        if target.casefold() != name.casefold():
                            dependency_columns.setdefault(target.casefold(), set()).add(field.casefold())

        groups, available_groups, matched_groups = self._select_rule_groups(
            question, sql_query, canonical_concepts, bpor_terminology_matches, intent_groups
        )
        if groups:
            selected["grouped_semantic_rules"] = groups
        selected["selection_metadata"] = {
            "selected_metrics": [m.get("name") for metrics in metrics_by_table.values()
                                 for m in metrics if m.get("name")],
            "candidate_join_requirements": candidate_join_requirements,
            "available_rule_groups": available_groups,
            "candidate_rule_groups": matched_groups,
            "rule_context_complete": False,
            "selection_method": "phrase_canonical_and_intent_candidate_matching" if context else "phrase_and_canonical_candidate_matching",
            "grouped_validation_pending_adapter": False,
            "intent_candidate_selection": sorted(candidates),
            "intent_mapped_rule_groups": sorted(intent_groups.intersection(matched_groups)),
            "intent_mapped_columns": {k: sorted(v) for k, v in intent_columns.items()},
            "intent_mapped_metrics": sorted(intent_metrics.intersection(m.get("name") for metrics in metrics_by_table.values() for m in metrics)),
        }

        # -----------------------------------------------------
        # Select tables, metrics and columns
        # -----------------------------------------------------

        for table in self.layer.get("tables", []):

            table_name = table.get("table", "")

            if not table_name:
                continue

            # Select relevant metrics.

            selected_metrics = metrics_by_table[table_name.casefold()]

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
                or table_name.casefold() in dependency_columns
                or (is_bpor and table_name.casefold() == "studybpor" and bool(groups))
            ):
                continue

            required_columns = self._required_metric_columns(
                selected_metrics,
                table_name,
            )

            required_columns.update(dependency_columns.get(table_name.casefold(), set()))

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

        # Logical associations are independent of metrics and physical FKs.
        for association in self.layer.get("logical_associations", []):
            endpoints = [(str(association.get("from_table", "")).casefold(), association.get("from_column")),
                         (str(association.get("to_table", "")).casefold(), association.get("to_column"))]
            if not all(key in selected_tables for key, _ in endpoints):
                continue
            selected.setdefault("logical_associations", []).append(association)
            for key, field in endpoints:
                source = next(t for t in self.layer["tables"] if t["table"].casefold() == key)
                cols = selected_tables[key]["columns"]
                for column in source["columns"]:
                    if column.get("name") == field and column not in cols:
                        cols.append(column)

        # -----------------------------------------------------
        # Return selected semantic context
        # -----------------------------------------------------

        selected["tables"] = list(
            selected_tables.values()
        )

        return json.dumps(
            selected,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )