
import json
import ast
from typing import Any, Dict, List, Optional

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLSemanticValidator:
    """
    Database-independent deterministic SQL validator.

    Validates structured rules defined in database
    semantic layers.

    Semantic rules requiring contextual interpretation
    are delegated to the Reflection Agent.
    """

    SUPPORTED_VALIDATION_TYPES = {
        "required_column",
        "required_order_by",
        "required_limit",
        "count_query",
        "row_count",
        "distinct_aggregation",
        "required_filter",
        "exclude_null",
        "exclude_blank",
        "specialty_assignment_scope",
    }

    def __init__(self, dialect: str = "sqlite"):
        self.dialect = dialect

    # -------------------------------------------------
    # SQL PARSING
    # -------------------------------------------------

    def parse_sql(self, sql_query: str):
        """
        Parse a single SQL SELECT statement.
        """

        if not sql_query or not sql_query.strip():
            return None

        try:
            statements = sqlglot.parse(
                sql_query,
                read=self.dialect
            )

            if len(statements) != 1:
                return None

            statement = statements[0]

            if not isinstance(statement, exp.Select):
                return None

            return statement

        except ParseError:
            return None

    # -------------------------------------------------
    # VALIDATION RESULT
    # -------------------------------------------------

    @staticmethod
    def create_result(
        rule: Dict[str, Any],
        status: str,
        evidence: str,
        validation_method: str = "deterministic"
    ) -> Dict[str, Any]:

        return {
            "rule_id": rule.get("rule_id"),
            "rule": rule.get("description", ""),
            "validation_type": rule.get("validation_type"),
            "mandatory": rule.get("mandatory", False),
            "status": status,
            "evidence": evidence,
            "validation_method": validation_method,
            **{key: rule[key] for key in (
                "rule_scope", "rule_group", "parent_table", "parent_metric",
                "parent_column", "severity", "failure_condition", "validation_sql",
                "expected_result", "recommended_action", "applies_to", "applies_when"
            ) if key in rule}
        }

    # -------------------------------------------------
    # RULE EXTRACTION
    # -------------------------------------------------

    def extract_validation_rules(self, semantic_context, question_intents=None) -> List[Dict[str, Any]]:
        """Normalise flat and grouped rules without modifying source context."""
        if isinstance(semantic_context, str):
            semantic_context = json.loads(semantic_context)
        if not isinstance(semantic_context, dict):
            raise TypeError("Semantic context must be an object.")

        rules = []
        seen = {}

        def collect(value, scope, group=None, table=None, metric=None, column=None):
            if isinstance(value, dict):
                if "rules" in value:
                    collect(value["rules"], scope, group, table, metric, column)
                else:
                    for name, definition in value.items():
                        collect(definition, scope, name, table, metric, column)
                return
            if not isinstance(value, list):
                raise TypeError(f"Invalid validation rules at {scope}/{group}")
            for original in value:
                if not isinstance(original, dict) or not original.get("rule_id"):
                    raise ValueError(f"Invalid rule at {scope}/{group}")
                rule = dict(original)
                rule.setdefault("description", rule.get("validation", ""))
                rule.setdefault("validation_type", "semantic")
                # Severity is not an explicit mandatory-enforcement policy.
                rule.setdefault("mandatory", False)
                rule["rule_scope"] = scope
                if group is not None:
                    rule["rule_group"] = group
                if table is not None:
                    rule["parent_table"] = table
                if metric is not None:
                    rule["parent_metric"] = metric
                if column is not None:
                    rule["parent_column"] = column
                key = rule["rule_id"]
                if key in seen:
                    if seen[key] != rule:
                        raise ValueError(f"Conflicting validation rule: {key}")
                    continue
                seen[key] = rule
                rules.append(rule)

        collect(semantic_context.get("validation_rules", []), "database")
        collect(semantic_context.get("grouped_semantic_rules", {}).get(
            "validation_rules", {}), "database")
        for table in semantic_context.get("tables", []):
            name = table.get("table")
            collect(table.get("validation_rules", []), "table", table=name)
            for metric in table.get("metrics", []):
                collect(metric.get("validation_rules", []), "metric", table=name,
                        metric=metric.get("name", metric.get("metric")))
            for column in table.get("columns", []):
                collect(column.get("validation_rules", []), "column", table=name,
                        column=column.get("name"))
        if (str(semantic_context.get("database", "")).casefold().removesuffix("_rag") == "cpms"
                and ("specialty_assignment_context" in semantic_context
                     or (isinstance(question_intents, dict)
                         and "specialty_assignment_context" in question_intents))):
            rules = [r for r in rules if r["rule_id"] != "RECRUITMENT_SPECIALTY_001"]
            rules.append({"rule_id": "CPMS_SPECIALTY_SCOPE_001",
                          "description": "Enforce the requested specialty assignment scope independently of clinical specialty and metric grain.",
                          "validation_type": "specialty_assignment_scope",
                          "table": "StudySpecialty", "column": "IsManagingSpecialty",
                          "mandatory": True, "rule_scope": "database",
                          "assignment_context": semantic_context.get("specialty_assignment_context")})
        return rules

    # -------------------------------------------------
    # RULE APPLICABILITY
    # -------------------------------------------------

    @staticmethod
    def is_applicable(rule: Dict[str, Any], question_intents: Any) -> Optional[bool]:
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

    # -------------------------------------------------
    # REQUIRED SELECTED COLUMN
    # -------------------------------------------------

    def validate_required_column(
        self,
        parsed_query,
        rule: Dict[str, Any]
    ) -> Dict[str, Any]:

        required_column = rule.get("column")

        if not required_column:
            return self.create_result(
                rule,
                "UNKNOWN",
                "No required column is defined."
            )

        selected_columns = set()
        contains_wildcard = False

        for expression in parsed_query.expressions:

            selected_expression = (
                expression.this
                if isinstance(expression, exp.Alias)
                else expression
            )

            if isinstance(selected_expression, exp.Star):
                contains_wildcard = True

            elif isinstance(selected_expression, exp.Column):

                if isinstance(
                    selected_expression.this,
                    exp.Star
                ):
                    contains_wildcard = True
                else:
                    selected_columns.add(
                        selected_expression.name.lower()
                    )

        if required_column.lower() in selected_columns:
            return self.create_result(
                rule,
                "PASS",
                f"{required_column} is explicitly "
                f"included in the SELECT clause."
            )

        if contains_wildcard:
            return self.create_result(
                rule,
                "UNKNOWN",
                "Wildcard selection requires schema "
                "verification."
            )

        return self.create_result(
            rule,
            "FAIL",
            f"{required_column} is missing from the "
            f"explicit SELECT columns."
        )

    # -------------------------------------------------
    # REQUIRED ORDER BY
    # -------------------------------------------------

    def validate_required_order_by(
        self,
        parsed_query,
        rule: Dict[str, Any]
    ) -> Dict[str, Any]:

        required_column = rule.get("column")

        if not required_column:
            return self.create_result(
                rule,
                "UNKNOWN",
                "No ordering column is defined."
            )

        order_by = parsed_query.args.get("order")

        if order_by is None:
            return self.create_result(
                rule,
                "FAIL",
                "The outer query does not contain "
                "an ORDER BY clause."
            )

        ordered_columns = set()

        for expression in order_by.expressions:

            ordered_expression = expression.this

            if isinstance(ordered_expression, exp.Column):
                ordered_columns.add(
                    ordered_expression.name.lower()
                )

        if required_column.lower() in ordered_columns:
            return self.create_result(
                rule,
                "PASS",
                f"ORDER BY includes {required_column}."
            )

        return self.create_result(
            rule,
            "FAIL",
            f"ORDER BY does not explicitly include "
            f"{required_column}."
        )

    # -------------------------------------------------
    # REQUIRED LIMIT
    # -------------------------------------------------

    def validate_required_limit(
        self,
        parsed_query,
        rule: Dict[str, Any]
    ) -> Dict[str, Any]:

        maximum = rule.get("maximum")

        if not isinstance(maximum, int) or maximum < 1:
            return self.create_result(
                rule,
                "UNKNOWN",
                "The rule has no valid maximum limit."
            )

        limit = parsed_query.args.get("limit")

        if limit is None:
            return self.create_result(
                rule,
                "FAIL",
                "The outer query does not contain "
                "a LIMIT clause."
            )

        limit_expression = limit.expression

        if not isinstance(limit_expression, exp.Literal):
            return self.create_result(
                rule,
                "UNKNOWN",
                "The LIMIT value is not a literal."
            )

        try:
            limit_value = int(limit_expression.this)

        except (ValueError, TypeError):
            return self.create_result(
                rule,
                "UNKNOWN",
                "The LIMIT value cannot be verified."
            )

        if 1 <= limit_value <= maximum:
            return self.create_result(
                rule,
                "PASS",
                f"LIMIT {limit_value} satisfies the "
                f"maximum permitted limit of {maximum}."
            )

        return self.create_result(
            rule,
            "FAIL",
            f"LIMIT {limit_value} is outside the "
            f"permitted range of 1 to {maximum}."
        )

    # -------------------------------------------------
    # QUERY FILTER SIGNATURE
    # -------------------------------------------------

    def query_signature(self, parsed_query):
        """
        Produce a conservative structural signature
        for comparing simple record and count queries.

        This is not a general SQL equivalence checker.
        """

        if parsed_query.args.get("joins"):
            return None

        if parsed_query.args.get("group"):
            return None

        if parsed_query.args.get("having"):
            return None

        if parsed_query.args.get("distinct"):
            return None

        if parsed_query.find(exp.Subquery):
            return None

        if parsed_query.find(exp.CTE):
            return None

        tables = list(parsed_query.find_all(exp.Table))

        if len(tables) != 1:
            return None

        where = parsed_query.args.get("where")

        table_signature = tables[0].sql(
            dialect=self.dialect,
            normalize=True
        )

        where_signature = (
            where.sql(
                dialect=self.dialect,
                normalize=True
            )
            if where is not None
            else ""
        )

        return (
            table_signature,
            where_signature
        )

    # -------------------------------------------------
    # COUNT QUERY VALIDATION
    # -------------------------------------------------

    def validate_count_query(
        self,
        parsed_query,
        rule: Dict[str, Any],
        execution_history: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        """
        Verify that a corresponding count query was
        executed and returned a complete result.

        Currently supports simple COUNT(*) queries
        over a single table with matching filters.
        """

        if execution_history is None:
            return self.create_result(
                rule,
                "UNKNOWN",
                "SQL execution history is unavailable."
            )

        record_signature = self.query_signature(
            parsed_query
        )

        if record_signature is None:
            return self.create_result(
                rule,
                "UNKNOWN",
                "The record query requires more advanced "
                "SQL equivalence validation."
            )

        count_query_found = False

        for execution in execution_history:

            query = execution.get("query", "")

            parsed_count = self.parse_sql(query)

            if parsed_count is None:
                continue

            if len(parsed_count.expressions) != 1:
                continue

            expression = parsed_count.expressions[0]

            if isinstance(expression, exp.Alias):
                expression = expression.this

            if not isinstance(expression, exp.Count):
                continue

            count_query_found = True

            # Only COUNT(*) is supported in this
            # initial deterministic implementation.

            if not isinstance(expression.this, exp.Star):
                continue

            if parsed_count.args.get("limit") is not None:
                continue

            if parsed_count.args.get("offset") is not None:
                continue

            count_signature = self.query_signature(
                parsed_count
            )

            if count_signature != record_signature:
                continue

            result = str(execution.get("result", ""))

            if execution.get("sql_executed") is not True:
                continue

            if execution.get("result_complete") is not True:
                continue

            if "[RESULT TRUNCATED" in result.upper():
                continue

            # Explicit invalid execution metadata must never confirm a count.
            # Legacy records may omit these two fields.
            if execution.get("result_truncated", False) is not False:
                continue
            if execution.get("execution_error"):
                continue
            # SQLDatabase returns a string representation of a list of rows.
            # Accept exactly one row, one non-negative integer; reject bools.
            try:
                rows = ast.literal_eval(result) if len(result) <= 4096 else None
            except (ValueError, SyntaxError, TypeError, RecursionError):
                continue
            if not (isinstance(rows, list) and len(rows) == 1
                    and isinstance(rows[0], (tuple, list)) and len(rows[0]) == 1
                    and type(rows[0][0]) is int and rows[0][0] >= 0):
                continue

            return self.create_result(
                rule,
                "PASS",
                "A corresponding COUNT(*) query was "
                "successfully executed using matching "
                f"table and filtering conditions. "
                f"Result: {result}"
            )

        if count_query_found:
            return self.create_result(
                rule,
                "UNKNOWN",
                "A count query was identified, but "
                "matching filters, aggregation semantics "
                "or successful execution could not "
                "be verified."
            )

        return dict(self.create_result(
            rule,
            "FAIL",
            "No corresponding count query was found "
            "in the supplied SQL execution history."
        ), failure_type="missing_count_evidence")

    # -------------------------------------------------
    # INDIVIDUAL RULE VALIDATION
    # -------------------------------------------------

    def validate_metric_aggregation(self, parsed_query, rule):
        """Check simple single-table aggregate shape, not full query correctness."""
        def unresolved(message):
            return self.create_result(rule, "UNKNOWN", message,
                                      validation_method="llm_required")

        table_name = rule.get("table") or rule.get("parent_table")
        if not isinstance(table_name, str) or not table_name:
            return unresolved("Metric source table is not defined.")
        # Only a direct outer table is supported. Correlated EXISTS in WHERE
        # does not multiply outer rows; joins and derived tables may do so.
        source = parsed_query.args.get("from_") or parsed_query.args.get("from")
        table = source.this if source is not None else None
        if (not isinstance(table, exp.Table) or parsed_query.args.get("joins")
                or parsed_query.find(exp.CTE) or parsed_query.args.get("distinct")
                or parsed_query.args.get("limit") or parsed_query.args.get("offset")
                or parsed_query.args.get("having")):
            return unresolved("Complex query shape requires contextual aggregation verification.")
        if table.name.casefold() != table_name.casefold():
            return unresolved("The outer source does not match the metric table.")
        # Restrict to one directly projected COUNT, allowing grouping columns.
        projections = [e.this if isinstance(e, exp.Alias) else e
                       for e in parsed_query.expressions]
        counts = [e for e in projections if isinstance(e, exp.Count)]
        if len(counts) != 1 or any(not isinstance(e, (exp.Count, exp.Column))
                                   for e in projections):
            return unresolved("No unambiguous directly projected COUNT; equivalent expressions require review.")
        count = counts[0]
        if count.args.get("expressions"):
            return unresolved("Multiple COUNT arguments require review.")
        arg = count.this
        if rule.get("validation_type") == "row_count":
            if isinstance(arg, exp.Star) or (isinstance(arg, exp.Literal)
                    and not arg.is_string and arg.this == "1"):
                return self.create_result(rule, "PASS", "Direct row count over the metric table; filters and answer correctness are separate checks.")
            if isinstance(arg, exp.Distinct):
                return self.create_result(rule, "FAIL", "DISTINCT changes the required activity-row counting grain.")
            return unresolved("COUNT of an expression may depend on nullability or conditional logic.")
        column = rule.get("column") or rule.get("parent_column")
        if not isinstance(column, str) or not column:
            return unresolved("Distinct-count column is not defined.")
        if isinstance(arg, exp.Star):
            return self.create_result(rule, "FAIL", "COUNT(*) does not enforce distinct entity counting.")
        if not isinstance(arg, exp.Distinct) or len(arg.expressions) != 1:
            return unresolved("Distinct aggregation cannot be verified from this expression.")
        selected = arg.expressions[0]
        if not isinstance(selected, exp.Column):
            return unresolved("Distinct expression may transform the required entity identifier.")
        if selected.table and selected.table.casefold() != table.alias_or_name.casefold():
            return unresolved("Column qualifier does not match the metric source.")
        if selected.name.casefold() != column.split(".")[-1].casefold():
            return self.create_result(rule, "FAIL", f"Distinct count uses {selected.name}, not {column}.")
        return self.create_result(rule, "PASS", f"Direct COUNT(DISTINCT {column}) over the metric table; other filters are separate checks.")

    def validate_metric_filter(self, parsed_query, rule):
        """Conservative checks for direct filters and shared-study EXISTS."""
        def result(status, message):
            return self.create_result(rule, status, message,
                validation_method="llm_required" if status == "UNKNOWN" else "deterministic")

        def source(query):
            f = query.args.get("from_") or query.args.get("from")
            return f.this if f is not None else None

        def unwrap(node):
            while isinstance(node, exp.Paren):
                node = node.this
            return node

        def conjuncts(node):
            node = unwrap(node)
            if isinstance(node, exp.And):
                return conjuncts(node.this) + conjuncts(node.expression)
            return [node] if node is not None else []

        def col_matches(node, table, name, qualified=False):
            return (isinstance(node, exp.Column) and node.name.casefold() == name.casefold()
                    and (node.table.casefold() == table.alias_or_name.casefold()
                         if node.table else not qualified))

        kind = rule.get("validation_type")
        target = rule.get("table") or rule.get("parent_table")
        column = rule.get("column") or rule.get("parent_column")
        if not isinstance(target, str) or not isinstance(column, str):
            return result("UNKNOWN", "Filter table or column is not defined.")
        outer = source(parsed_query)
        if (not isinstance(outer, exp.Table) or parsed_query.args.get("joins")
                or parsed_query.find(exp.CTE)):
            return result("UNKNOWN", "Complex source or join requires contextual filter verification.")
        where = parsed_query.args.get("where")
        terms = conjuncts(where.this if where is not None else None)
        if any(t.find(exp.Or) for t in terms):
            return result("UNKNOWN", "OR conditions require verification of all possible filter paths.")
        table = outer
        if outer.name.casefold() != target.casefold():
            # Only the explicit CPMS shared-study association is supported.
            if (outer.name.casefold(), target.casefold()) != ("studyparticipantactivity", "studyspecialty"):
                return result("UNKNOWN", "Filter source differs from the outer metric table.")
            candidates = []
            for term in terms:
                if not isinstance(term, exp.Exists) or not isinstance(term.this, exp.Select):
                    continue
                q = term.this
                inner = source(q)
                if (not isinstance(inner, exp.Table) or inner.name.casefold() != target.casefold()
                        or inner.alias_or_name.casefold() == outer.alias_or_name.casefold()
                        or any(q.args.get(k) for k in ("joins", "group", "having", "limit", "offset"))
                        or any(e.find(exp.AggFunc) for e in q.expressions)):
                    continue
                w = q.args.get("where")
                inner_terms = conjuncts(w.this if w is not None else None)
                def correlated(t):
                    return isinstance(t, exp.EQ) and any(
                        col_matches(a, inner, "StudyId", True) and col_matches(b, outer, "StudyId", True)
                        for a,b in ((t.this,t.expression),(t.expression,t.this)))
                if any(correlated(t) for t in inner_terms):
                    candidates.append((inner, inner_terms))
            if len(candidates) != 1:
                return result("UNKNOWN", "A unique positively correlated specialty EXISTS could not be verified.")
            table, terms = candidates[0]
        def matches(node):
            return col_matches(node, table, column.split(".")[-1], table is not outer)
        def literal_matches(node, value):
            if not isinstance(node, exp.Literal):
                return False
            if isinstance(value, str):
                return node.is_string and node.this == value
            return isinstance(value, int) and not node.is_string and node.this == str(value)
        if kind == "required_filter":
            if rule.get("operator") != "=" or not isinstance(rule.get("value"), (str, int)):
                return result("UNKNOWN", "Only explicit equality to a string or integer is supported.")
            for t in terms:
                if isinstance(t, exp.EQ) and any(matches(a) and literal_matches(b, rule["value"])
                    for a,b in ((t.this,t.expression),(t.expression,t.this))):
                    return result("PASS", "Required equality is enforced by a conjunctive filter in the verified source scope.")
            if any(t.find(exp.Select) or t.find(exp.Or) for t in terms):
                return result("UNKNOWN", "Nested or alternative filtering requires contextual verification.")
            if all(isinstance(t, exp.EQ) and isinstance(t.this, exp.Column) and isinstance(t.expression, exp.Literal) for t in terms):
                return result("FAIL", "Required equality is missing from the simple conjunctive filters.")
            return result("UNKNOWN", "Required equality not established; equivalent predicates may exist.")
        if table is not outer:
            return result("UNKNOWN", "Cross-table missing-value checks require contextual verification.")
        if kind == "exclude_null":
            for t in terms:
                if isinstance(t, exp.Not) and isinstance(unwrap(t.this), exp.Is):
                    p = unwrap(t.this)
                    if matches(p.this) and isinstance(p.expression, exp.Null):
                        return result("PASS", "Explicit IS NOT NULL filter.")
        if kind == "exclude_blank":
            for t in terms:
                if isinstance(t, exp.NEQ):
                    for a,b in ((t.this,t.expression),(t.expression,t.this)):
                        if (isinstance(a, exp.Trim) and matches(a.this)
                                and not a.args.get("expression") and not a.args.get("position")
                                and literal_matches(b, "")):
                            return result("PASS", "TRIM(column) <> empty string excludes empty and space-only values.")
        projections = [e.this if isinstance(e, exp.Alias) else e for e in parsed_query.expressions]
        counts = [e for e in projections if isinstance(e, exp.Count)]
        direct = (len(counts) == 1 and all(isinstance(e, (exp.Count, exp.Column)) for e in projections)
                  and isinstance(counts[0].this, exp.Distinct)
                  and len(counts[0].this.expressions) == 1 and matches(counts[0].this.expressions[0]))
        if direct and kind == "exclude_null":
            return result("PASS", "Direct COUNT(DISTINCT column) excludes NULL implicitly.")
        if direct and kind == "exclude_blank" and not terms:
            return result("FAIL", "Direct distinct count alone does not exclude blank values.")
        if direct and kind == "exclude_blank" and len(terms) == 1:
            t = terms[0]
            if isinstance(t, exp.NEQ) and any(matches(a) and literal_matches(b, "") for a,b in ((t.this,t.expression),(t.expression,t.this))):
                return result("FAIL", "Untrimmed comparison does not exclude space-only values.")
        return result("UNKNOWN", "Missing-value exclusion could not be established deterministically.")

    def validate_specialty_assignment_scope(self, query, rule, question_intents):
        """Conservative structural check, not a proof of SQL equivalence."""
        def result(status, evidence, uncertainty_type=None):
            if status == "UNKNOWN" and uncertainty_type is None:
                uncertainty_type = "unsupported_sql_structure"
            allowed = (status == "UNKNOWN" and
                       uncertainty_type == "unsupported_sql_structure")
            check = self.create_result(rule, status, evidence,
                validation_method="llm_required" if allowed else "deterministic")
            check.update(uncertainty_type=uncertainty_type,
                         llm_required=allowed, llm_resolution_allowed=allowed)
            return check

        scope = rule.get("assignment_context")
        if scope is None:
            return result("UNKNOWN", "Selected specialty assignment scope metadata is missing or null.", "missing_semantic_context")
        if not isinstance(scope, dict) or type(scope.get("resolved")) is not bool:
            return result("UNKNOWN", "Invalid assignment scope metadata.", "invalid_semantic_context")
        if scope.get("resolved") is not True:
            return result("UNKNOWN", "Specialty assignment scope is unresolved.", "unresolved_question_intent")
        name = scope.get("scope")
        if name not in ("unrestricted", "managing_only", "non_managing_only"):
            return result("UNKNOWN", "Unsupported assignment scope.", "invalid_semantic_context")
        value = {"managing_only": 1, "non_managing_only": 0}.get(name)
        expected = None if value is None else {"table": "StudySpecialty", "column": "IsManagingSpecialty", "operator": "=", "value": value}
        if (scope.get("required_filter") != expected or
                scope.get("prohibit_assignment_filter") is not (name == "unrestricted")):
            return result("UNKNOWN", "Inconsistent assignment scope metadata.", "invalid_semantic_context")
        if isinstance(question_intents, dict) and "specialty_assignment_context" in question_intents:
            other = question_intents["specialty_assignment_context"]
            if not isinstance(other, dict) or any(other.get(k) != scope.get(k) for k in
                    ("scope", "resolved", "required_filter", "prohibit_assignment_filter")):
                return result("UNKNOWN", "Intent and selected assignment scopes disagree.", "conflicting_semantic_context")
        if query is None:
            return result("UNKNOWN", "SQL could not be parsed.", "sql_parse_failure")

        def source(q):
            f = q.args.get("from_") or q.args.get("from")
            return f.this if f is not None else None
        def unwrap(n):
            while isinstance(n, exp.Paren):
                n = n.this
            return n
        def terms(n):
            n = unwrap(n)
            if isinstance(n, exp.And):
                return terms(n.this) + terms(n.expression)
            return [] if n is None else [n]
        def where(q):
            w = q.args.get("where")
            return terms(w.this if w is not None else None)
        def col(n, t, field, qualified=False):
            return (isinstance(n, exp.Column) and n.name.casefold() == field.casefold()
                    and (n.table.casefold() == t.alias_or_name.casefold() if n.table else not qualified))
        def flag(n):
            return isinstance(n, exp.Column) and n.name.casefold() == "ismanagingspecialty"
        def flags(n):
            return [c for c in n.find_all(exp.Column) if flag(c)]
        def complex_source(q):
            return any(q.args.get(k) for k in ("joins", "having", "qualify", "with", "with_"))

        outer = source(query)
        if not isinstance(outer, exp.Table) or complex_source(query) or query.find(exp.CTE):
            return result("UNKNOWN", "Complex source or join requires contextual verification.")
        outer_terms = where(query)
        target = outer
        relevant = outer_terms
        selects = list(query.find_all(exp.Select))
        if outer.name.casefold() == "studyspecialty":
            if len(selects) != 1:
                return result("UNKNOWN", "Multiple query scopes require review.")
        else:
            if outer.name.casefold() not in ("studyparticipantactivity", "study"):
                return result("UNKNOWN", "Unsupported outer source for specialty association.")
            candidates = []
            for t in outer_terms:
                if not isinstance(t, exp.Exists) or not isinstance(t.this, exp.Select):
                    continue
                inner = source(t.this)
                if (not isinstance(inner, exp.Table) or inner.name.casefold() != "studyspecialty"
                        or inner.alias_or_name.casefold() == outer.alias_or_name.casefold()
                        or complex_source(t.this) or any(t.this.args.get(k) for k in ("group", "limit", "offset"))
                        or any(e.find(exp.AggFunc) for e in t.this.expressions)):
                    continue
                it = where(t.this)
                key = "Id" if outer.name.casefold() == "study" else "StudyId"
                if any(isinstance(x, exp.EQ) and any(col(a, inner, "StudyId", True) and col(b, outer, key, True)
                       for a,b in ((x.this,x.expression),(x.expression,x.this))) for x in it):
                    candidates.append((inner, it))
            if len(candidates) != 1 or len(selects) != 2:
                return result("UNKNOWN", "A unique positive correlated specialty EXISTS could not be verified.")
            target, relevant = candidates[0]
        # Reject alternative or nested predicate structures rather than infer equivalence.
        if any(t.find(exp.Or) or t.find(exp.Select) for t in relevant):
            return result("UNKNOWN", "Alternative or nested specialty predicates require review.")
        found = []
        recognised = []
        for t in relevant:
            refs = flags(t)
            if not refs:
                continue
            if not isinstance(t, exp.EQ) or len(refs) != 1:
                return result("UNKNOWN", "Non-simple assignment predicate requires review.")
            for a,b in ((t.this,t.expression),(t.expression,t.this)):
                if (col(a,target,"IsManagingSpecialty",target is not outer)
                        and isinstance(b,exp.Literal) and not b.is_string and b.this in ("0","1")):
                    found.append(int(b.this)); recognised.append(a); break
            else:
                return result("UNKNOWN", "Assignment predicate or qualifier cannot be verified.")
        # Only bare projections/group/order references are harmless for this filter check.
        for c in flags(query):
            if any(c is x for x in recognised):
                continue
            parent = c.parent
            if isinstance(parent, exp.Alias):
                parent = parent.parent
            if isinstance(parent, (exp.Select, exp.Group, exp.Ordered)) and col(c,target,"IsManagingSpecialty",target is not outer):
                continue
            return result("UNKNOWN", "Assignment reference outside the supported filter scope requires review.")
        if len(set(found)) > 1:
            return result("UNKNOWN", "Conflicting assignment predicates require review.")
        if name == "unrestricted":
            return result("FAIL" if found else "PASS", "Unrequested assignment equality restricts results." if found else "No assignment restriction in the supported SQL shape.")
        return result("PASS" if found and found[0] == value else "FAIL",
                      f"Required assignment equality is IsManagingSpecialty = {value}; observed {found}.")

    def validate_rule(
        self,
        parsed_query,
        rule: Dict[str, Any],
        question_intents: Any,
        execution_history: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:

        if rule.get("validation_type") == "specialty_assignment_scope":
            return self.validate_specialty_assignment_scope(parsed_query, rule, question_intents)

        applicability = self.is_applicable(
            rule,
            question_intents
        )

        if applicability is False:
            return self.create_result(
                rule,
                "NOT_APPLICABLE",
                "The rule does not apply to the "
                "identified question intents."
            )

        if applicability is None:
            return self.create_result(
                rule,
                "UNKNOWN",
                "Rule applicability could not be "
                "established. Assess applicability before compliance.",
                validation_method="llm_required"
            )

        validation_type = rule.get("validation_type")

        if validation_type == "semantic":
            return self.create_result(
                rule,
                "UNKNOWN",
                "Contextual semantic verification is required by the Reflection Agent. "
                "For grouped rules, assess applicability before compliance; "
                "selection alone does not establish applicability.",
                validation_method="llm_required"
            )

        if parsed_query is None:
            return self.create_result(
                rule,
                "UNKNOWN",
                "The SQL query could not be parsed "
                "as a supported SELECT statement."
            )

        if validation_type in {"row_count", "distinct_aggregation"}:
            return self.validate_metric_aggregation(parsed_query, rule)

        if validation_type in {"required_filter", "exclude_null", "exclude_blank"}:
            return self.validate_metric_filter(parsed_query, rule)

        if validation_type == "required_column":
            return self.validate_required_column(
                parsed_query,
                rule
            )

        if validation_type == "required_order_by":
            return self.validate_required_order_by(
                parsed_query,
                rule
            )

        if validation_type == "required_limit":
            return self.validate_required_limit(
                parsed_query,
                rule
            )

        if validation_type == "count_query":
            return self.validate_count_query(
                parsed_query,
                rule,
                execution_history
            )

        return self.create_result(
            rule,
            "UNKNOWN",
            f"Validation type '{validation_type}' "
            f"is not currently implemented.",
            validation_method="unsupported"
        )

    # -------------------------------------------------
    # OVERALL MANDATORY RULE COMPLIANCE
    # -------------------------------------------------

    @staticmethod
    def derive_mandatory_rule_compliance(
        results: List[Dict[str, Any]],
        rule_context_complete: bool = False
    ) -> str:

        mandatory_results = [
            result
            for result in results
            if result.get("mandatory")
            and result.get("status") != "NOT_APPLICABLE"
        ]

        statuses = [
            result["status"]
            for result in mandatory_results
        ]

        if "FAIL" in statuses:
            return "FAIL"

        if "UNKNOWN" in statuses:
            return "UNKNOWN"

        if not rule_context_complete:
            return "UNKNOWN"

        if not statuses:
            return "NOT_APPLICABLE"

        if all(status == "PASS" for status in statuses):
            return "PASS"

        return "UNKNOWN"

    # -------------------------------------------------
    # MAIN VALIDATION METHOD
    # -------------------------------------------------

    def validate(
        self,
        sql_query: str,
        semantic_context,
        question_intents: Optional[Any] = None,
        execution_history: Optional[List[Dict]] = None,
        rule_context_complete: bool = False
    ) -> Dict[str, Any]:

        question_intents = question_intents or []

        parsed_query = self.parse_sql(sql_query)

        rules = self.extract_validation_rules(
            semantic_context, question_intents=question_intents
        )

        results = []

        for rule in rules:

            result = self.validate_rule(
                parsed_query=parsed_query,
                rule=rule,
                question_intents=question_intents,
                execution_history=execution_history
            )

            results.append(result)

        applicable_results = [
            result
            for result in results
            if result["status"] != "NOT_APPLICABLE"
        ]

        failed_rules = [
            result
            for result in applicable_results
            if result["status"] == "FAIL"
        ]

        unknown_rules = [
            result
            for result in applicable_results
            if result["status"] == "UNKNOWN"
        ]

        llm_required_rules = [
            result
            for result in applicable_results
            if result["validation_method"] == "llm_required"
        ]

        overall_status = (
            self.derive_mandatory_rule_compliance(
                results,
                rule_context_complete
            )
        )

        return {
            "sql_query": sql_query,
            "sql_parsed": parsed_query is not None,
            "question_intents": question_intents,
            "total_rules": len(rules),
            "applicable_or_unresolved_rules": len(
                applicable_results
            ),
            "passed_rules": sum(
                result["status"] == "PASS"
                for result in applicable_results
            ),
            "failed_rules": failed_rules,
            "unknown_rules": unknown_rules,
            "llm_required_rules": llm_required_rules,
            "mandatory_rule_compliance": overall_status,
            "business_rule_checks": applicable_results,
            "all_rule_checks": results
        }
