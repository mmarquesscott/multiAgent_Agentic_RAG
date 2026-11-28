
import json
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
            "validation_method": validation_method
        }

    # -------------------------------------------------
    # RULE EXTRACTION
    # -------------------------------------------------

    def extract_validation_rules(
        self,
        semantic_context
    ) -> List[Dict[str, Any]]:
        """
        Extract validation rules from the selected
        semantic context.

        Supports database-level, table-level,
        metric-level and column-level rules.
        """

        if isinstance(semantic_context, str):
            semantic_context = json.loads(
                semantic_context
            )

        rules = []

        rules.extend(
            semantic_context.get("validation_rules", [])
        )

        for table in semantic_context.get("tables", []):

            rules.extend(
                table.get("validation_rules", [])
            )

            for metric in table.get("metrics", []):
                rules.extend(
                    metric.get("validation_rules", [])
                )

            for column in table.get("columns", []):
                rules.extend(
                    column.get("validation_rules", [])
                )

        return rules

    # -------------------------------------------------
    # RULE APPLICABILITY
    # -------------------------------------------------

    @staticmethod
    def is_applicable(
        rule: Dict[str, Any],
        question_intents: List[str]
    ) -> Optional[bool]:
        """
        Determine whether a rule applies to the
        identified question intents.

        True: applicable.
        False: not applicable.
        None: applicability cannot be established.
        """

        applies_to = rule.get("applies_to", [])

        if not applies_to:
            return True

        if not question_intents:
            return None

        return bool(
            set(applies_to).intersection(question_intents)
        )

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

        return self.create_result(
            rule,
            "FAIL",
            "No corresponding count query was found "
            "in the supplied SQL execution history."
        )

    # -------------------------------------------------
    # INDIVIDUAL RULE VALIDATION
    # -------------------------------------------------

    def validate_rule(
        self,
        parsed_query,
        rule: Dict[str, Any],
        question_intents: List[str],
        execution_history: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:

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
                "established."
            )

        validation_type = rule.get("validation_type")

        if validation_type == "semantic":
            return self.create_result(
                rule,
                "UNKNOWN",
                "Contextual semantic verification is "
                "required by the Reflection Agent.",
                validation_method="llm_required"
            )

        if parsed_query is None:
            return self.create_result(
                rule,
                "UNKNOWN",
                "The SQL query could not be parsed "
                "as a supported SELECT statement."
            )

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
        question_intents: Optional[List[str]] = None,
        execution_history: Optional[List[Dict]] = None,
        rule_context_complete: bool = False
    ) -> Dict[str, Any]:

        question_intents = question_intents or []

        parsed_query = self.parse_sql(sql_query)

        rules = self.extract_validation_rules(
            semantic_context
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
