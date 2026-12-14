import ast
from copy import deepcopy
import json
import time
import re
import tiktoken

from langchain_community.tools.sql_database.tool import QuerySQLCheckerTool

from pydantic import PrivateAttr

from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import create_engine, inspect
from sqlalchemy.pool import NullPool

from src.agents.sql_constants import (
    SQL_AGENT_PREFIX,
    SQL_CORRECTION_FEEDBACK_HEADER,
    SQL_CORRECTION_FEEDBACK_FOOTER,
    SQL_CORRECTION_RULES,
    SQL_QUERY_INTENT_CLASSIFICATION,
    SQL_EXECUTION_RULES,
    SQL_TOOL_CALL_RULE,
    SQL_RESULT_SIZE_CONTROL,
    SQL_SEMANTIC_INTERPRETATION_RULES,
    CPMS_SEMANTIC_RULES,
    BPOR_SEMANTIC_RULES,
    SCHEMA_ONLY_SQL_AGENT_PREFIX,
    SCHEMA_ONLY_SQL_QUERY_INTENT_CLASSIFICATION,
    SCHEMA_ONLY_SQL_EXECUTION_RULES,
    SCHEMA_ONLY_SQL_TOOL_CALL_RULE,
    SCHEMA_ONLY_SQL_RESULT_SIZE_CONTROL,
    SCHEMA_ONLY_SQL_SEMANTIC_INTERPRETATION_RULES,
)

from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_community.agent_toolkits import (
    SQLDatabaseToolkit,
    create_sql_agent,
)

from langchain_openai import ChatOpenAI


import logging

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

class LimitedSQLQueryTool(QuerySQLDatabaseTool):

    name: str = "sql_db_query"

    def _run(self, query: str, run_manager=None):

        try:

            result = super()._run(
                query,
                run_manager=run_manager
            )

        except Exception as exc:

            return (
                f"Error: {type(exc).__name__}: {exc}"
            )

        # LangChain may return an empty string when
        # a valid SELECT query returns no records.

        if result == "":
            return "[]"

        result_text = str(result)

        # Preserve database error responses.
        # Errors must not be confused with truncated
        # successful SQL results.

        if result_text.lstrip().lower().startswith(
            "error:"
        ):
            return result_text

        max_chars = 12000

        if len(result_text) > max_chars:

            return (
                result_text[:max_chars]
                + "\n[RESULT TRUNCATED: "
                "Reduce the page size while preserving "
                "the required columns, filters and "
                "deterministic ordering.]"
            )

        # A legacy SQLDatabase may shorten string cells before this tool
        # receives them. Treat ellipsis-ended cells conservatively as
        # potentially incomplete, rather than asserting completeness.
        try:
            rows = ast.literal_eval(result_text)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            rows = None
        # SQLDatabase stores its configured cell limit in this attribute.
        # If unavailable, retain conservative detection for compatibility.
        cell_limit = getattr(self.db, "_max_string_length", None)
        if cell_limit != 0 and isinstance(rows, list) and any(
            isinstance(value, str) and value.endswith("...")
            for row in rows if isinstance(row, (tuple, list))
            for value in row
        ):
            return result_text + "\n[RESULT TRUNCATED: Possible cell-level shortening; retrieve complete values.]"

        return result_text

class SQLCheckerLimitError(RuntimeError):
    """Raised when SQL checker execution limits are exceeded."""
    pass


class ControlledSQLCheckerTool(QuerySQLCheckerTool):

    max_checker_calls: int = 5
    max_checker_time: float = 60.0

    _checked_queries: dict[str, str] = PrivateAttr(
        default_factory=dict
    )

    _call_count: int = PrivateAttr(default=0)

    _start_time: float = PrivateAttr(default=0.0)

    def reset(self):

        self._checked_queries.clear()
        self._call_count = 0
        self._start_time = time.perf_counter()

    def _run(self, query: str, run_manager=None):

        if self._start_time == 0.0:
            self._start_time = time.perf_counter()

        self._call_count += 1

        elapsed = (
            time.perf_counter() - self._start_time
        )

        logger.info(
            "SQL checker invocation: %s/%s",
            self._call_count,
            self.max_checker_calls
        )

        # Enforce checker invocation limit.
        if self._call_count > self.max_checker_calls:

            raise SQLCheckerLimitError(
                "SQL checker invocation limit exceeded. "
                "Generate the required SQL, check it once "
                "and execute it using sql_db_query."
            )

        # Check elapsed time before another LLM request.
        if elapsed >= self.max_checker_time:

            raise SQLCheckerLimitError(
                "SQL checker time budget exceeded."
            )

        query_key = query.strip()

        # Prevent repeated LLM checks.
        if query_key in self._checked_queries:

            logger.warning(
                "Duplicate SQL checker call blocked: %s",
                query
            )

            return (
                "This SQL has already been checked. "
                "Execute the following SQL now using "
                "sql_db_query:\n\n"
                + self._checked_queries[query_key]
            )

        # Perform the original LangChain SQL check.
        checked_sql = super()._run(
            query,
            run_manager=run_manager
        )

        # Cache both the original and corrected SQL.
        self._checked_queries[query_key] = checked_sql

        self._checked_queries[
            checked_sql.strip()
        ] = checked_sql

        return checked_sql
class LimitedSQLDatabaseToolkit(SQLDatabaseToolkit):

    enable_semantic_layer: bool = True

    def get_tools(self):

        tools = super().get_tools()
        updated_tools = []

        for tool in tools:

            # Control SQL result size
            if tool.name == "sql_db_query":

                tool = LimitedSQLQueryTool(
                    db=self.db
                )

            # Control schema retrieval guidance
            elif tool.name == "sql_db_schema":

                tool.description = (
                    "Retrieve the physical schema of specified tables. " +
                    ("Use the semantic layer to identify the minimum "
                     "set of tables necessary to answer the question. "
                     if self.enable_semantic_layer else
                     "Use the physical schema to identify the minimum "
                     "set of tables necessary to answer the question. ") +
                    "Retrieve only schemas of tables required for "
                    "the requested entities, metrics, dimensions, "
                    "filters or joins. "
                    "If the required schemas are already available, "
                    "proceed to SQL generation. "
                    "Retrieve additional schemas only when necessary "
                    "to resolve uncertainty or correct SQL errors. "
                    "Input: comma-separated table names."
                )

            elif tool.name == "sql_db_query_checker":

                tool = ControlledSQLCheckerTool(
                    db=self.db,
                    llm=self.llm,
                    max_checker_calls=5,
                    max_checker_time=60.0,
                    description=(
                        "Check a generated SQLite query for "
                        "syntax and common SQL errors. "
                        "Check each distinct SQL query only once. "
                        "After checking, immediately execute "
                        "the returned SQL using sql_db_query. "
                        "Do not repeatedly check unchanged SQL. "
                        "Only check again when the query has "
                        "been materially modified or an execution "
                        "error requires correction. "
                        "SQL checking does not provide "
                        "database evidence."
                    )
                )

            updated_tools.append(tool)

        return updated_tools

class SQLAgent:
    """SQL agent for CPMS_RAG and BPoR SQLite databases."""

    DATABASE_CONFIG = {
        "CPMS_RAG": "CPMS_RAG.db",
        "BPoR": "BPoR_RAG.db",
    }

    def __init__(
        self,
        database_name: str = "CPMS_RAG",
        model: str = "gpt-4o-mini",
        enable_semantic_layer: bool = True,
    ):

        # 1. Identify database
        database_key = database_name.casefold()

        matches = [
            name for name in self.DATABASE_CONFIG
            if name.casefold() == database_key
        ]

        if not matches:
            raise ValueError(
                f"Unsupported database: {database_name}"
            )

        self.database_name = matches[0]

        # 2. Locate SQLite database
        self.db_path = (
            PROJECT_ROOT
            / "data"
            / self.DATABASE_CONFIG[self.database_name]
        )

        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}"
            )

        logger.info("Database: %s", self.database_name)
        logger.debug("Database path: %s", self.db_path)

        # 3. Load semantic layer
        if not isinstance(enable_semantic_layer, bool):
            raise TypeError("enable_semantic_layer must be bool")
        self.enable_semantic_layer = enable_semantic_layer
        self.semantic_layer = (
            self.load_semantic_layer(self.database_name)
            if enable_semantic_layer else {}
        )

        # 4. Connect to SQLite database (read-only)
        engine = create_engine(
            f"sqlite:///file:{self.db_path.as_posix()}?mode=ro&uri=true",
            poolclass=NullPool,
        )

        self.engine = engine

        # 5. Configure database tables
        if self.database_name == "CPMS_RAG":

            inspector = inspect(engine)

            # Discover physical tables in CPMS_RAG.db
            allowed_tables = inspector.get_table_names()

            EXPECTED_TABLES = {
                "Study",
                "StudyParticipantActivity",
                "StudySpecialty",
                "StudySubSpecialty",
                "StudyStatusHistory",
            }

            available_tables = set(inspect(engine).get_table_names())

            missing_tables = EXPECTED_TABLES - available_tables

            if missing_tables:
                raise ValueError(
                    f"Missing required CPMS tables: {sorted(missing_tables)}"
                )

            allowed_tables = sorted(EXPECTED_TABLES)

            logger.debug(
                "\nCPMS RAG tables:\n%s",
                "\n".join(f"- {table}" for table in allowed_tables)
            )

            # Expose only the imported tables
            self.db = SQLDatabase(
                engine,
                include_tables=allowed_tables,
                view_support=False,
                sample_rows_in_table_info=0,
                indexes_in_table_info=False,
                max_string_length=0,
            )

        else:
            inspector = inspect(engine)

            expected_tables = {"studyBPoR"}

            available_tables = set(
                inspector.get_table_names()
            )

            missing_tables = expected_tables - available_tables

            if missing_tables:
                raise ValueError(
                    f"Missing BPoR tables: {sorted(missing_tables)}"
                )

            expected_columns = {
                "plannedSampleSize",
                "ukSampleSize",
                "sampleSizeUnit",
                "sampleSizeQualifier",
                "sampleSizeParseStatus",
            }

            available_columns = {
                column["name"]
                for column in inspector.get_columns("studyBPoR")
            }

            missing_columns = expected_columns - available_columns

            if missing_columns:
                raise ValueError(
                    f"Missing BPoR derived columns: "
                    f"{sorted(missing_columns)}"
                )

            logger.info(
                "BPoR schema validation passed: %s columns",
                len(available_columns)
            )

            self.db = SQLDatabase(
                engine,
                include_tables=["studyBPoR"],
                view_support=False,
                sample_rows_in_table_info=0,
                indexes_in_table_info=False,
                max_string_length=0,
            )

        logger.debug(
            "Available SQL tables: %s",
            self.db.get_usable_table_names()
        )

        # 6. Initialise LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=0,
            timeout=30,
            max_retries=1,
        )

        # 7. Create SQL toolkit
        self.toolkit = LimitedSQLDatabaseToolkit(
            db=self.db,
            llm=self.llm,
            enable_semantic_layer=self.enable_semantic_layer
        )
       
        if self.enable_semantic_layer:
            # 8. Build semantic instructions

            semantic_context = json.dumps(
                self.semantic_layer,
                indent=2,
                ensure_ascii=False,
            )

            # Select database-specific rules
            database_rules = {
                "CPMS_RAG": CPMS_SEMANTIC_RULES,
                "BPoR": BPOR_SEMANTIC_RULES,
            }

            specific_rules = database_rules[
                self.database_name
            ]

            semantic_instructions = f"""
DATABASE: {self.database_name}

SEMANTIC LAYER:
{semantic_context}

{specific_rules}
"""

            # Escape JSON braces for LangChain
            semantic_instructions = (
                semantic_instructions
                .replace("{", "{{")
                .replace("}", "}}")
            )

            # Construct the complete SQL prompt prefix
            prefix = "\n\n".join([
                SQL_AGENT_PREFIX,
                SQL_QUERY_INTENT_CLASSIFICATION,
                SQL_SEMANTIC_INTERPRETATION_RULES,
                SQL_EXECUTION_RULES,
                SQL_RESULT_SIZE_CONTROL,
                SQL_TOOL_CALL_RULE,
                semantic_instructions,
            ])

        else:
            semantic_context = specific_rules = semantic_instructions = ""
            prefix = "\n\n".join([
                SCHEMA_ONLY_SQL_AGENT_PREFIX,
                SCHEMA_ONLY_SQL_QUERY_INTENT_CLASSIFICATION,
                SCHEMA_ONLY_SQL_SEMANTIC_INTERPRETATION_RULES,
                SCHEMA_ONLY_SQL_EXECUTION_RULES,
                SCHEMA_ONLY_SQL_RESULT_SIZE_CONTROL,
                SCHEMA_ONLY_SQL_TOOL_CALL_RULE,
            ])
        self.prompt_prefix = prefix

        # 9. Token diagnostics

        encoding = tiktoken.encoding_for_model(model)

        logger.debug(
            "Semantic layer tokens: %s",
            len(encoding.encode(semantic_context))
        )

        logger.debug(
            "Database-specific rules tokens: %s",
            len(encoding.encode(specific_rules))
        )

        logger.debug(
            "Semantic instructions tokens: %s",
            len(encoding.encode(semantic_instructions))
        )

        logger.debug(
            "Complete SQL prompt prefix tokens: %s",
            len(encoding.encode(prefix))
        )

        # 10. Create SQL agent

        self.agent = create_sql_agent(
            llm=self.llm,
            toolkit=self.toolkit,
            prefix=prefix,
            verbose=False,
            agent_type="tool-calling",
            top_k=10,
            max_iterations=10,
            max_execution_time=60,
            early_stopping_method="force",
            agent_executor_kwargs={
                "return_intermediate_steps": True
            },
        )

        logger.info(
            "\n=== SQL EXECUTOR CONFIGURATION ===\n"
            "Database: %s\n"
            "Source file: %s\n"
            "Executor type: %s\n"
            "Max iterations: %s\n"
            "Max execution time: %s\n"
            "Early stopping method: %s",
            self.database_name,
            Path(__file__).resolve(),
            type(self.agent).__name__,
            self.agent.max_iterations,
            self.agent.max_execution_time,
            self.agent.early_stopping_method
        )
        logger.info(
            "SQLAgent initialised: %s",
            self.database_name
        )

        logger.debug(
            "\n=== AVAILABLE SQL TOOLS ===\n%s",
            "\n".join(
                f"- {tool.name} ({type(tool).__name__})"
                for tool in self.toolkit.get_tools()
            )
        )

    @staticmethod
    def load_semantic_layer(database_name: str) -> dict:

        semantic_layer_names = {
            "CPMS_RAG": "cpms_semantic_layer.json",
            "CPMS": "cpms_semantic_layer.json",
            "BPoR": "bpor_semantic_layer.json",
        }

        filename = semantic_layer_names.get(database_name)

        if filename is None:
            raise ValueError(
                f"No semantic layer configured for: {database_name}"
            )

        path = (
            PROJECT_ROOT
            / "data"
            / "semantic_layers"
            / filename
        )

        logger.debug(
            "\n=== SEMANTIC LAYER DEBUG ===\n"
            "Database: %s\n"
            "Semantic layer path: %s\n"
            "File exists: %s",
            database_name,
            path.resolve(),
            path.is_file()
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Semantic layer not found: {path}"
            )

        with open(path, "r", encoding="utf-8") as f:
            semantic_layer = json.load(f)

        logger.info("Semantic layer loaded successfully")

        logger.debug(
            "Top-level keys: %s",
            list(semantic_layer.keys())
        )

        return semantic_layer
    @staticmethod
    def extract_sql_query(tool_input: Any) -> str:
        """
        Extract the SQL statement from a LangChain
        SQL tool invocation.
        """

        if isinstance(tool_input, dict):

            query = tool_input.get("query", "")

        elif isinstance(tool_input, str):

            query = tool_input

        else:

            return ""

        return str(query).strip()

    @staticmethod
    def classify_sql_result(
        observation: Any
    ) -> Dict[str, Any]:
        """
        Classify the observable outcome of a SQL
        tool invocation.

        Execution success and result completeness
        are assessed independently.
        """

        if observation is None:

            return {
                "sql_executed": False,
                "result_complete": False,
                "result_truncated": False,
                "execution_error": (
                    "No SQL observation was returned."
                )
            }

        observation_text = str(
            observation
        ).strip()

        if not observation_text:

            return {
                "sql_executed": False,
                "result_complete": False,
                "result_truncated": False,
                "execution_error": (
                    "Empty or unavailable observation."
                )
            }

        error_patterns = [
            r"^\s*Error:",
            r"^\s*Error executing query:",
            r"^\s*\(sqlite3\.\w*Error\)",
            r"^\s*sqlalchemy\.exc\.",
        ]

        has_error = any(
            re.search(
                pattern,
                observation_text,
                flags=re.IGNORECASE
            )
            for pattern in error_patterns
        )

        if has_error:

            return {
                "sql_executed": False,
                "result_complete": False,
                "result_truncated": False,
                "execution_error": observation_text
            }

        truncation_patterns = [
            r"\[RESULT TRUNCATED:",
            r"\[OUTPUT TRUNCATED:",
        ]

        result_truncated = any(
            re.search(
                pattern,
                observation_text,
                flags=re.IGNORECASE
            )
            for pattern in truncation_patterns
        )

        if result_truncated:

            return {
                "sql_executed": True,
                "result_complete": False,
                "result_truncated": True,
                "execution_error": None
            }

        return {
            "sql_executed": True,
            "result_complete": True,
            "result_truncated": False,
            "execution_error": None
        }

    def build_execution_history(
        self,
        query_steps: List,
        attempt: int,
        starting_query_id: int = 1
    ) -> List[Dict[str, Any]]:
        """
        Convert LangChain SQL intermediate steps
        into structured execution records.

        The resulting records can be consumed by
        SQLSemanticValidator and ReflectionAgent.
        """

        execution_history = []

        for query_id, (action, observation) in enumerate(
            query_steps,
            start=starting_query_id
        ):

            sql_query = self.extract_sql_query(
                action.tool_input
            )

            classification = self.classify_sql_result(
                observation
            )

            execution_record = {
                "query_id": query_id,
                "attempt": attempt,
                "database": self.database_name,
                "query": sql_query,
                "result": (
                    str(observation)
                    if observation is not None
                    else None
                ),
                **classification
            }

            execution_history.append(
                execution_record
            )

        return execution_history
    
    @staticmethod
    def build_correction_feedback_block(feedback: dict | None) -> str:
        """Validate external feedback without changing the supplied dictionary."""
        if feedback is None:
            return ""
        if not isinstance(feedback, dict):
            raise TypeError("correction_feedback must be a dictionary or None")
        if feedback.get("action") not in ("REGENERATE_SQL", "RETRIEVE_EVIDENCE"):
            raise ValueError("Unsupported SQL correction action")
        if feedback.get("retry_allowed") is not True:
            raise ValueError("Correction must be explicitly permitted")
        previous_sql = feedback.get("previous_sql")
        if not isinstance(previous_sql, str) or not previous_sql.strip():
            raise ValueError("Previous SQL is required")
        for key in ("failed_dimensions", "failed_rule_ids", "correction_instructions"):
            values = feedback.get(key)
            if not isinstance(values, list) or any(
                not isinstance(v, str) or not v.strip() for v in values
            ):
                raise ValueError(f"Invalid correction feedback: {key}")
        if not feedback["correction_instructions"]:
            raise ValueError("Correction instructions are required")
        payload = json.dumps(feedback, ensure_ascii=False, allow_nan=False)
        if len(payload) > 20000:
            raise ValueError("Correction feedback exceeds character limit")
        return (
            SQL_CORRECTION_FEEDBACK_HEADER
            + payload
            + SQL_CORRECTION_FEEDBACK_FOOTER
            + SQL_CORRECTION_RULES
        )

    def answer(
        self,
        question: str,
        semantic_context: str = "",
        correction_feedback: dict | None = None,
    ):
        """
        Generate and execute SQL against the
        selected database.

        Supports question-specific semantic context.

        Supports CPMS_RAG and BPoR.

        - Maximum of two agent attempts.
        - Preserves raw intermediate steps.
        - Generates structured execution history.
        - Separates SQL execution from completeness.
        - Preserves unsuccessful SQL executions.
        - Distinguishes generated answers from
          independently verified answers.
        """

        if not self.enable_semantic_layer:
            if (semantic_context or "").strip():
                raise ValueError("Schema-only mode rejects semantic context")
            if correction_feedback is not None:
                raise ValueError("Schema-only mode rejects reflection feedback")
        correction_block = self.build_correction_feedback_block(correction_feedback)

        max_attempts = 2

        all_intermediate_steps = []
        all_query_steps = []
        execution_history = []
        agent_errors = []
        attempt_history = []

        # Preserve the existing acceptance flag
        # for compatibility with Supervisor Graph.

        sql_executed = False
        sql_attempted = False
        answer_generated = False
        iteration_limit_reached = False

        accepted_attempt = None
        final_sql_query = None
        final_sql_result = None

        answer = ""
        previous_feedback = ""
        attempts_used = 0

        start_time = time.perf_counter()

        # =============================================
        # PREPARE DYNAMIC SEMANTIC CONTEXT
        # =============================================

        semantic_context = (
            semantic_context or ""
        ).strip()

        semantic_context_block = ""

        if semantic_context:

            semantic_context_block = f"""

QUESTION-SPECIFIC SEMANTIC CONTEXT

The following context has been selected for
the current question from the domain-specific
semantic layer.

{semantic_context}

SEMANTIC CONTEXT INSTRUCTIONS:

- Use the selected tables, columns, terminology
  and business rules to guide SQL generation.

- Verify table and column names against the
  actual database schema.

- Preserve the specific clinical condition
  requested by the user.

- Treat associated categories as supporting
  retrieval context, not clinically validated
  equivalent terms.

- Respect negation and protected entities.

- Do not perform category expansion when
  allow_category_expansion is false.

- Distinguish candidate study records from
  contextually verified clinical matches.

- Preserve the evidence columns required
  for subsequent semantic validation.

- The selected context is not an exhaustive
  representation of the database schema.

- Retrieve additional schema information
  when required by the question.

END OF QUESTION-SPECIFIC SEMANTIC CONTEXT
"""

        logger.debug(
            "\n=== SQL AGENT SEMANTIC CONTEXT ===\n"
            "Dynamic semantic context supplied: %s\n"
            "Semantic context characters: %s",
            bool(semantic_context),
            len(semantic_context)
        )

        if semantic_context:
            logger.debug(
                "\n=== DYNAMIC SEMANTIC CONTEXT ===\n"
                "%s\n"
                "=== END DYNAMIC SEMANTIC CONTEXT ===",
                semantic_context
            )

        # =============================================
        # SQL AGENT ATTEMPTS
        # =============================================

        for attempt in range(1, max_attempts + 1):

            attempts_used = attempt

            logger.info(
                "\n=== SQL AGENT ATTEMPT %s/%s ===\n"
                "Database: %s",
                attempt,
                max_attempts,
                self.database_name
            )

            if attempt == 1:

                agent_question = question

            else:

                retry_definition_rule = (
                    "- Apply the semantic definitions for\n  the selected database."
                    if self.enable_semantic_layer else
                    "- Use the physical schema and observed database values."
                )
                retry_candidate_rule = (
                    "applicable semantic rules" if self.enable_semantic_layer
                    else "the available database evidence"
                )
                agent_question = f"""
Original question:
{question}

PREVIOUS ATTEMPT FEEDBACK:
{previous_feedback}

Correct the problems identified in the
previous attempt.

You MUST:

- Verify the required tables and columns
  against the actual database schema.

{retry_definition_rule}

- Generate a valid SQLite SELECT query.

- Execute the query using sql_db_query.

- Correct SQL errors before returning
  a final answer.

- If the previous result was truncated,
  reduce the previous page size while
  preserving the required evidence columns,
  filters and deterministic ordering.

- Do not repeat the same truncated query
  with an unchanged page size.

- Retrieve a separate candidate count
  when required by the question or
  {retry_candidate_rule}.

- Do not confuse a textual candidate count
  with a verified semantic match count.

- Answer the original question using
  the available database evidence.

- Clearly disclose incomplete evidence.

Never invent tables, columns or results.
"""

            # =========================================
            # ENRICH AGENT INPUT
            # =========================================

            if semantic_context_block:

                agent_question = (
                    agent_question
                    + semantic_context_block
                )

            agent_question += correction_block

            agent_question += """

MANDATORY EXECUTION REQUIREMENT:

Follow this SQL tool sequence:

1. Identify the required tables.
2. Retrieve the necessary physical schema.
3. Generate the SQL query.
4. Check the SQL query once.
5. Execute the checked SQL using sql_db_query.
6. Inspect the actual database results.
7. Generate the proposed answer.

Never repeatedly check an unchanged SQL query.

After sql_db_query_checker returns a query,
the next action must be SQL execution unless
a material correction is required.

Only check a query again when it has been
modified or an execution error requires correction.

SQL checking is not SQL execution.

Do not return a description of intended actions.

Do not finish with statements such as:
"I will generate the SQL query" or
"I will execute the query".

A final database answer must be based on
actual SQL execution results.

"""

            logger.debug(
                "\n=== SQL AGENT INPUT ===\n"
                "%s\n"
                "=== END SQL AGENT INPUT ===",
                agent_question
            )

            attempt_record = {
                "attempt": attempt,
                "candidate_answer": None,
                "retry_feedback": previous_feedback if attempt > 1 else None,
                "generated_retry_feedback": None,
                "execution_time": None,
                "accepted": False,
                "execution_history": [],
                "error_type": None,
            }
            attempt_history.append(attempt_record)
            attempt_start = time.perf_counter()

            # =========================================
            # INVOKE SQL AGENT
            # =========================================

            try:

                for tool in self.agent.tools:

                    if isinstance(tool, ControlledSQLCheckerTool):

                        tool.reset()

                result = self.agent.invoke({
                    "input": agent_question
                })

            except Exception as exc:

                previous_feedback = (
                    f"Agent execution raised "
                    f"{type(exc).__name__}: {exc}"
                )

                attempt_record.update(
                    execution_time=time.perf_counter() - attempt_start,
                    error_type=type(exc).__name__,
                    generated_retry_feedback=previous_feedback,
                )
                agent_errors.append({
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc)
                })

                logger.error(
                    "\n=== AGENT EXECUTION ERROR ===\n%s",
                    previous_feedback
                )

                continue

            elapsed = (
                time.perf_counter() - attempt_start
            )

            # =========================================
            # CAPTURE RAW INTERMEDIATE STEPS
            # =========================================

            attempt_record["execution_time"] = elapsed
            steps = (
                result.get("intermediate_steps") or []
            )

            all_intermediate_steps.extend(steps)

            query_steps = [
                (action, observation)
                for action, observation in steps
                if action.tool == "sql_db_query"
            ]

            all_query_steps.extend(query_steps)

            sql_attempted = bool(all_query_steps)

            # =========================================
            # BUILD STRUCTURED EXECUTION HISTORY
            # =========================================

            current_execution_history = (
                self.build_execution_history(
                    query_steps=query_steps,
                    attempt=attempt,
                    starting_query_id=(
                        len(execution_history) + 1
                    )
                )
            )

            execution_history.extend(
                current_execution_history
            )
            attempt_record["execution_history"] = deepcopy(current_execution_history)

            current_executed_queries = [
                record
                for record in current_execution_history
                if record["sql_executed"]
            ]

            current_complete_queries = [
                record
                for record in current_execution_history
                if record["sql_executed"]
                and record["result_complete"]
            ]

            current_truncated_queries = [
                record
                for record in current_execution_history
                if record["result_truncated"]
            ]

            current_failed_queries = [
                record
                for record in current_execution_history
                if not record["sql_executed"]
            ]

            # =========================================
            # ATTEMPT DIAGNOSTICS
            # =========================================

            logger.info(
                "\n=== ATTEMPT DIAGNOSTICS ===\n"
                "Execution time: %.2f seconds\n"
                "Intermediate steps: %s\n"
                "SQL queries attempted: %s\n"
                "SQL queries executed: %s\n"
                "Complete SQL results: %s\n"
                "Truncated SQL results: %s\n"
                "Failed SQL executions: %s",
                elapsed,
                len(steps),
                len(query_steps),
                len(current_executed_queries),
                len(current_complete_queries),
                len(current_truncated_queries),
                len(current_failed_queries)
            )

            logger.debug(
                "\n=== SQL AGENT OUTPUT ===\n"
                "%s\n"
                "=== END SQL AGENT OUTPUT ===",
                result.get("output")
            )

            # Display raw tool execution details.

            for index, (action, observation) in enumerate(
                steps,
                start=1
            ):

                                logger.debug(
                    "\n=== STEP %s ===\n"
                    "Tool: %s\n"
                    "Input: %s\n"
                    "Observation: %s",
                    index,
                    action.tool,
                    action.tool_input,
                    str(observation)[:1000]
                )

            # =========================================
            # STRUCTURED EXECUTION DIAGNOSTICS
            # =========================================

            logger.debug(
                "\n=== STRUCTURED SQL EXECUTION HISTORY ==="
            )

            for record in current_execution_history:

                logger.debug(
                    "\nQuery ID: %s\n"
                    "Attempt: %s\n"
                    "SQL query: %s\n"
                    "SQL executed: %s\n"
                    "Result complete: %s\n"
                    "Result truncated: %s\n"
                    "Execution error: %s",
                    record["query_id"],
                    record["attempt"],
                    record["query"],
                    record["sql_executed"],
                    record["result_complete"],
                    record["result_truncated"],
                    record["execution_error"]
                )

            # =========================================
            # ASSESS FINAL SQL QUERY
            # =========================================

            final_execution = (
                current_execution_history[-1]
                if current_execution_history
                else None
            )

            final_query_successful = bool(
                final_execution
                and final_execution["sql_executed"]
                and final_execution["result_complete"]
            )

            # =========================================
            # ASSESS GENERATED ANSWER
            # =========================================

            candidate_answer = str(
                result.get("output") or ""
            ).strip()

            attempt_record["candidate_answer"] = candidate_answer

            stopped_early = (
                "agent stopped due to"
                in candidate_answer.lower()
            )

            if stopped_early:

                iteration_limit_reached = True

            incomplete_answer = (
                not candidate_answer
                or stopped_early
            )

            # Preserve the original acceptance
            # behaviour for Supervisor Graph.
            #
            # Semantic verification will be performed
            # separately by the deterministic validator
            # and Reflection Agent.

            if (
                final_query_successful
                and not incomplete_answer
            ):

                sql_executed = True
                answer_generated = True

                accepted_attempt = attempt
                attempt_record["accepted"] = True

                answer = candidate_answer

                final_sql_query = (
                    final_execution["query"]
                )

                final_sql_result = (
                    final_execution["result"]
                )

                logger.info(
                    "\nSQL EXECUTION SUCCESSFUL\n"
                    "Proposed answer generated.\n"
                    "Semantic verification pending."
                )

                break

            # =========================================
            # PREPARE RETRY FEEDBACK
            # =========================================

            if not current_execution_history:

                previous_feedback = (
                    "The previous attempt terminated "
                    "without executing a SQL query.\n\n"

                    "Previous agent output:\n"
                    f"{candidate_answer}\n\n"

                    "Inspecting the database schema "
                    "does not constitute SQL execution.\n"

                    "Do not return a description of "
                    "your intended actions.\n"

                    "Generate a valid SQL SELECT query "
                    "and execute it using sql_db_query "
                    "before returning the answer."
                )

            elif not final_query_successful:

                previous_feedback = (
                    f"Previous SQL query:\n"
                    f"{final_execution['query']}\n\n"
                    f"SQL executed: "
                    f"{final_execution['sql_executed']}\n"
                    f"Result complete: "
                    f"{final_execution['result_complete']}\n"
                    f"Result truncated: "
                    f"{final_execution['result_truncated']}\n"
                    f"Execution error: "
                    f"{final_execution['execution_error']}\n\n"
                    f"Database response:\n"
                    f"{str(final_execution['result'])[:2000]}"
                )

            else:

                previous_feedback = (
                    "SQL returned complete results, "
                    "but the agent did not produce "
                    "a complete proposed answer."
                )

            attempt_record["generated_retry_feedback"] = previous_feedback
            logger.debug(
                "\n=== RETRY FEEDBACK ===\n"
                "%s\n"
                "=== END RETRY FEEDBACK ===",
                previous_feedback
            )

        # =============================================
        # HANDLE UNSUCCESSFUL ATTEMPTS
        # =============================================

        if not sql_executed:

            answer = (
                f"The SQL Agent could not produce "
                f"a complete database answer after "
                f"{attempts_used} attempts. "
                f"No verified final answer is available."
            )

        # =============================================
        # CONSOLIDATE EXECUTION METRICS
        # =============================================

        executed_queries = [
            record
            for record in execution_history
            if record["sql_executed"]
        ]

        complete_queries = [
            record
            for record in execution_history
            if record["sql_executed"]
            and record["result_complete"]
        ]

        truncated_queries = [
            record
            for record in execution_history
            if record["result_truncated"]
        ]

        failed_queries = [
            record
            for record in execution_history
            if not record["sql_executed"]
        ]

        any_sql_executed = bool(executed_queries)

        any_complete_result = bool(complete_queries)

        accepted_execution_history = [
            record
            for record in execution_history
            if record["attempt"] == accepted_attempt
        ]

        total_elapsed = (
            time.perf_counter() - start_time
        )

        # =============================================
        # FINAL EXECUTION DIAGNOSTICS
        # =============================================

        logger.info(
            "\n=== SQL AGENT DIAGNOSTICS ===\n"
            "Database: %s\n"
            "Attempts used: %s\n"
            "Accepted attempt: %s\n"
            "SQL attempted: %s\n"
            "SQL executed (legacy acceptance flag): %s\n"
            "Any SQL executed: %s\n"
            "Any complete SQL result: %s\n"
            "Total intermediate steps: %s\n"
            "Total SQL queries: %s\n"
            "Successfully executed SQL queries: %s\n"
            "Complete SQL results: %s\n"
            "Truncated SQL results: %s\n"
            "Failed SQL executions: %s\n"
            "Answer generated: %s\n"
            "Answer verified: %s\n"
            "Agent stopped early: %s\n"
            "Total execution time: %.2f seconds",
            self.database_name,
            attempts_used,
            accepted_attempt,
            sql_attempted,
            sql_executed,
            any_sql_executed,
            any_complete_result,
            len(all_intermediate_steps),
            len(execution_history),
            len(executed_queries),
            len(complete_queries),
            len(truncated_queries),
            len(failed_queries),
            answer_generated,
            False,
            iteration_limit_reached,
            total_elapsed
        )

        logger.debug(
            "\n=== SQL AGENT FINAL PROPOSED ANSWER ===\n"
            "%s\n"
            "=== END SQL AGENT FINAL PROPOSED ANSWER ===",
            answer
        )

        # =============================================
        # RETURN CONSOLIDATED SQL AGENT RESULT
        # =============================================

        return {

            # Existing fields retained for compatibility.

            "answer": answer,
            "source": "sql_database",
            "database": self.database_name,
            "intermediate_steps": all_intermediate_steps,
            "sql_attempted": sql_attempted,
            "sql_executed": sql_executed,
            "attempts": attempts_used,
            "execution_time": total_elapsed,

            # New structured execution fields.

            "execution_history": execution_history,
            "accepted_execution_history": (
                accepted_execution_history
            ),
            "accepted_attempt": accepted_attempt,
            "final_sql_query": final_sql_query,
            "final_sql_result": final_sql_result,

            # Execution metrics.

            "any_sql_executed": any_sql_executed,
            "any_complete_result": any_complete_result,
            "total_sql_queries": len(execution_history),
            "successful_sql_executions": len(
                executed_queries
            ),
            "complete_sql_results": len(
                complete_queries
            ),
            "truncated_sql_results": len(
                truncated_queries
            ),
            "failed_sql_executions": len(
                failed_queries
            ),

            # Answer status.

            "answer_generated": answer_generated,
            "answer_verified": False,
            "iteration_limit_reached": (
                iteration_limit_reached
            ),

            # Agent-level errors.

            "attempt_history": attempt_history,
            "agent_errors": agent_errors
        }