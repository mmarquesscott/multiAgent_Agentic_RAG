from typing import NotRequired, TypedDict, Optional, Any, Literal, List, Dict
import re
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.prompts.supervisor_prompt import SUPERVISOR_ROUTING_PROMPT

from langgraph.graph import StateGraph, START, END
from src.utils.evaluation_logger import save_evaluation_record
from pathlib import Path

from src.utils.semantic_context_selector import (
    SemanticContextSelector
)

import logging

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    question: str
    original_question: str
    current_question: str
    expanded_question: str
    route: Optional[str]

    website_docs: list
    dataset_docs: list
    sql_result: str | None

    website_context: str
    dataset_context: str

    context_grade: Optional[str]
    retry_count: int
    max_retries: int

    answer: str | None
    evaluation_record: dict | None
    sources: list[dict[str, Any]]
    question_id: NotRequired[str]
    question_type: NotRequired[str]
    evaluation_mode: bool
    canonical_concepts: List[str]
    protected_entities: List[Dict[str, Any]]
    semantic_expansions: List[Dict[str, Any]]
    ambiguous_terms: List[Dict[str, Any]]
    related_terms: List[Dict[str, Any]]
    bpor_terminology_matches: List[Dict[str, Any]]
    semantic_context: str
    question_intents: NotRequired[List[str]]
    sql_execution_history: NotRequired[List[Dict[str, Any]]]
    sql_validation_result: NotRequired[Dict[str, Any]]
    sql_full_execution_history: NotRequired[
        List[Dict[str, Any]]
    ]

    sql_accepted_execution_history: NotRequired[
        List[Dict[str, Any]]
    ]

    # Structured information retrieval evaluation
    sql_query: NotRequired[str]
    sql_executed: NotRequired[bool | None]
    sql_context: NotRequired[str]

    # Semantic context retrieval evaluation
    pre_sql_semantic_context: NotRequired[str]
    post_sql_semantic_context: NotRequired[str]

    # Reflexive validation and final response evaluation
    sql_answer: NotRequired[str | None]
    answer_published: NotRequired[bool | None]

class MultiAgentRAGGraph:
    def __init__(
        self,
        sql_agent_bpor,
        sql_agent_cpms,
        website_agent,
        reflection_agent,
        answer_agent,
    ):
        self.sql_agent_bpor = sql_agent_bpor
        self.sql_agent_cpms = sql_agent_cpms
        self.website_agent = website_agent
        self.reflection_agent = reflection_agent
        self.answer_agent = answer_agent
        self.router_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        self.graph = self._build_graph()

        # Initialise Semantic Context Selectors

        project_root = Path(__file__).resolve().parents[2]

        semantic_layer_directory = (
            project_root / "data" / "semantic_layers"
        )

        cpms_semantic_layer_path = (
            semantic_layer_directory / "cpms_semantic_layer.json"
        )

        bpor_semantic_layer_path = (
            semantic_layer_directory / "bpor_semantic_layer.json"
        )

        self.cpms_semantic_selector = SemanticContextSelector(
            cpms_semantic_layer_path
        )

        self.bpor_semantic_selector = SemanticContextSelector(
            bpor_semantic_layer_path
        )

    def _build_graph(self):
        graph = StateGraph(AgentState)

        graph.add_node("choose_source", self.choose_source)
        graph.add_node("sql_answer", self.sql_answer)
        graph.add_node("retrieve_context", self.retrieve_context)
        graph.add_node("grade_context", self.grade_context)
        graph.add_node("rewrite_question", self.rewrite_question)
        graph.add_node("generate_answer", self.generate_answer)
        graph.add_node("sql_bpor",self.run_sql_bpor)
        graph.add_node("sql_cpms",self.run_sql_cpms,)

        graph.add_edge(START, "choose_source")

        graph.add_conditional_edges(
            "choose_source",
            lambda state: state["route"],
            {
                "sql_bpor": "sql_bpor",
                "sql_cpms": "sql_cpms",
                "website": "retrieve_context",
            }
        )

        graph.add_edge("retrieve_context", "grade_context")

        graph.add_conditional_edges(
            "grade_context",
            self.route_after_grading,
            {
                "generate": "generate_answer",
                "rewrite": "rewrite_question",
                "fallback": "generate_answer",
            },
        )

        graph.add_edge("rewrite_question", "retrieve_context")
        graph.add_edge("sql_answer", END)
        graph.add_edge("generate_answer", END)

        return graph.compile()


    @staticmethod
    def _identify_bpor_question_intents(
        question: str,
        sql_query: str,
        terminology_matches: List[Dict[str, Any]],
    ) -> List[str]:

        question_lower = question.casefold()

        intents = set()

        # =========================================
        # 1. IDENTIFY COUNT REQUESTS
        # =========================================

        count_requested = bool(
            re.search(
                r"\b(how many|number of|count of|total number of)\b",
                question_lower,
            )
        )

        # =========================================
        # 2. IDENTIFY RECORD LIST REQUESTS
        # =========================================

        record_list_requested = bool(
            re.search(
                r"\b(what studies|which studies|list|show|find|"
                r"identify|give me|examples of)\b",
                question_lower,
            )
        )

        if record_list_requested:
            intents.add("record_list")

        if count_requested:
            intents.add("aggregate_count")

        if count_requested and record_list_requested:
            intents.add("record_list_with_total")

        # =========================================
        # 3. IDENTIFY PAGINATED RECORD RETRIEVAL
        # =========================================

        if record_list_requested and re.search(
            r"\b(LIMIT|OFFSET)\b",
            sql_query or "",
            flags=re.IGNORECASE,
        ):
            intents.add("paginated_record_list")

        # =========================================
        # 4. IDENTIFY CLINICAL DISCOVERY
        # =========================================

        clinical_matches = [
            match
            for match in (terminology_matches or [])
            if not match.get("protected", False)
            and match.get("semantic_type") in {
                "clinical_condition",
                "clinical_category",
            }
        ]

        if clinical_matches:
            intents.add("clinical_discovery")

        return sorted(intents)

    def run_sql_bpor(self, state):
        """Execute and validate a question against the BPoR database."""

        # 1. Retrieve question and normalisation metadata
        original_question = state["question"]

        question = (
            state.get("expanded_question")
            or original_question
        )

        canonical_concepts = state.get(
            "canonical_concepts", []
        )

        bpor_terminology_matches = state.get(
            "bpor_terminology_matches", []
        )

        logger.debug(
            "\n=== BPOR SEMANTIC INPUT ===\n"
            "Original question: %s\n"
            "Expanded question: %s\n"
            "Canonical concepts: %s\n"
            "BPoR terminology matches:\n%s",
            original_question,
            question,
            canonical_concepts,
            json.dumps(
                bpor_terminology_matches,
                indent=2,
                ensure_ascii=False,
            )
        )

        # 2. Retrieve semantic context before SQL generation
        pre_sql_semantic_context = (
            self.bpor_semantic_selector.get_context(
                question=original_question,
                sql_query="",
                canonical_concepts=canonical_concepts,
                bpor_terminology_matches=bpor_terminology_matches,
            )
        )

        logger.debug(
            "\n=== BPOR PRE-SQL SEMANTIC CONTEXT ===\n"
            "%s\n"
            "=== END BPOR PRE-SQL SEMANTIC CONTEXT ===",
            pre_sql_semantic_context
        )

        context_data = json.loads(pre_sql_semantic_context)

        for table in context_data.get("tables", []):

            logger.debug(
                "\nTable: %s\n"
                "Metrics: %s\n"
                "Columns: %s",
                table.get("table"),
                [
                    metric.get("name")
                    for metric in table.get("metrics", [])
                ],
                [
                    column.get("name")
                    for column in table.get("columns", [])
                ]
            )

        logger.debug(
            "Semantic context size: %s characters",
            len(pre_sql_semantic_context)
        )

        # 3. Execute the SQL Agent
        result = self.sql_agent_bpor.answer(
            question=question,
            semantic_context=pre_sql_semantic_context,
        )

        sql_answer = (
            result.get("answer")
            or result.get("output")
            or "No verified database answer is available."
        )

        sql_executed = result.get("sql_executed", False)

        execution_history = result.get(
            "execution_history"
        )


        accepted_execution_history = result.get(
            "accepted_execution_history"
        )

        validation_history = (
            accepted_execution_history
            if accepted_execution_history is not None
            else execution_history
        )

        logger.debug(
            "\n=== BPOR SQL EXECUTION HISTORY ===\n"
            "%s\n"
            "=== END BPOR SQL EXECUTION HISTORY ===",
            json.dumps(
                validation_history,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )

        intermediate_steps = result.get(
            "intermediate_steps", []
        ) or []

        # 4. Capture SQL execution evidence
        sources = []

        for action, observation in intermediate_steps:

            if action.tool != "sql_db_query":
                continue

            tool_input = action.tool_input

            if isinstance(tool_input, dict):
                sql_query = tool_input.get("query", "")
            else:
                sql_query = str(tool_input or "")

            sql_result = str(
                observation if observation is not None else ""
            )

            sources.append({
                "type": "sql_database",
                "database": "BPoR",
                "query": sql_query,
                "result": sql_result,
            })

        # 5. Handle unsuccessful SQL execution
        if not sql_executed or not sources:

            logger.warning("BPoR SQL execution failed.")

            logger.debug(
                "\n=== BPOR SQL EXECUTION FAILURE DETAILS ===\n"
                "%s\n"
                "=== END BPOR SQL EXECUTION FAILURE DETAILS ===",
                sql_answer
            )

            return {
                "sql_result": sql_answer,
                "answer": sql_answer,
                "context_grade": "NONE",
                "semantic_context": pre_sql_semantic_context,
                "sources": sources,

                # Structured information retrieval evaluation
                "sql_query": (
                    sources[-1]["query"] if sources else ""
                ),
                "sql_executed": sql_executed,
                "sql_context": "",
                "sql_execution_history": execution_history or [],

                # Semantic context retrieval evaluation
                "pre_sql_semantic_context": pre_sql_semantic_context,
                "post_sql_semantic_context": "",

                # Reflexive validation and response evaluation
                "sql_answer": sql_answer,
                "sql_validation_result": {},
                "answer_published": False,

                "sql_full_execution_history": execution_history or [],

                "sql_accepted_execution_history": (
                    accepted_execution_history or []
                ),
            }

        # 6. Retrieve the final executed SQL query
        final_source = sources[-1]

        sql_query = final_source["query"]

        sql_context = (
            f"Database: BPoR\n"
            f"SQL: {sql_query}\n"
            f"Result: {final_source['result']}"
        )

        # 7. Retrieve post-SQL semantic context
        semantic_context = (
            self.bpor_semantic_selector.get_context(
                question=original_question,
                sql_query=sql_query,
                canonical_concepts=canonical_concepts,
                bpor_terminology_matches=bpor_terminology_matches,
            )
        )

        logger.debug(
            "\n=== BPOR POST-SQL SEMANTIC CONTEXT ===\n"
            "%s\n"
            "=== END BPOR POST-SQL SEMANTIC CONTEXT ===",
            semantic_context
        )


        # =============================================
        # IDENTIFY QUESTION INTENTS
        # =============================================

        question_intents = (
            self._identify_bpor_question_intents(
                question=original_question,
                sql_query=sql_query,
                terminology_matches=bpor_terminology_matches,
            )
        )

        logger.debug(
            "\n=== BPOR QUESTION INTENTS ===\n"
            "Original question: %s\n"
            "Question intents: %s",
            original_question,
            question_intents
        )

        # 8. Invoke the Reflection Agent
        context_grade = self.reflection_agent.grade_context(
            question=original_question,
            sql_context=sql_context,
            sql_query=sql_query,
            semantic_context=semantic_context,
            sql_executed=sql_executed,
            proposed_answer=sql_answer,
            question_intents=question_intents,
            execution_history=validation_history,
        )

        validation_result = (
            self.reflection_agent.last_validation_result
        )

        # 9. Control publication of the answer
        if context_grade == "FULL":
            final_answer = sql_answer

        elif context_grade == "PARTIAL":
            final_answer = (
                "The database query was executed, but the "
                "Reflection Agent identified limitations "
                "in the supporting evidence or answer. "
                "A fully verified answer is not available."
            )

        else:
            final_answer = (
                "The available database evidence is insufficient "
                "to provide a verified answer."
            )

        # 10. Update the Supervisor Graph state
        return {
            "sql_result": sql_answer,
            "answer": final_answer,
            "sources": sources,
            "context_grade": context_grade,
            "semantic_context": semantic_context,
            "question_intents": question_intents,
            "sql_execution_history": validation_history or [],
            "sql_validation_result": validation_result,

            # Structured information retrieval evaluation
            "sql_query": sql_query,
            "sql_executed": sql_executed,
            "sql_context": sql_context,

            # Semantic context retrieval evaluation
            "pre_sql_semantic_context": pre_sql_semantic_context,
            "post_sql_semantic_context": semantic_context,

            # Reflexive validation and response evaluation
            "sql_answer": sql_answer,
            "answer_published": context_grade == "FULL",

            "sql_full_execution_history": execution_history or [],

            "sql_accepted_execution_history": (
                accepted_execution_history or []
            ),
        }



    
    def run_sql_cpms(self, state):
        """Execute a question against the CPMS database."""

        original_question = state["question"]

        question = (
            state.get("expanded_question")
            or original_question
        )

        canonical_concepts = state.get("canonical_concepts", [])

        logger.debug(
            "\n=== CPMS SEMANTIC INPUT ===\n"
            "Original question: %s\n"
            "Canonical concepts: %s",
            original_question,
            canonical_concepts
        )

        pre_sql_semantic_context = (
            self.cpms_semantic_selector.get_context(
                question=original_question,
                sql_query="",
                canonical_concepts=canonical_concepts,
            )
        )

                # Log the pre-SQL semantic context
        context_data = json.loads(pre_sql_semantic_context)

        logger.debug(
            "\n=== CPMS PRE-SQL SEMANTIC CONTEXT ===\n"
            "Canonical concepts: %s",
            context_data.get("canonical_concepts", [])
        )

        for table in context_data.get("tables", []):

            logger.debug(
                "\nTable: %s\n"
                "Metrics: %s\n"
                "Columns: %s",
                table.get("table"),
                [
                    metric.get("name")
                    for metric in table.get("metrics", [])
                ],
                [
                    column.get("name")
                    for column in table.get("columns", [])
                ]
            )

        logger.debug(
            "Semantic context size: %s characters",
            len(pre_sql_semantic_context)
        )

        # Execute the SQL Agent.
        # Execute the SQL Agent with selected semantic context.
        result = self.sql_agent_cpms.answer(
            question=question,
            semantic_context=pre_sql_semantic_context,
        )

        # Capture SQL execution histories for evaluation.
        execution_history = (
            result.get("execution_history")
            if isinstance(result, dict)
            else None
        )

        accepted_execution_history = (
            result.get("accepted_execution_history")
            if isinstance(result, dict)
            else None
        )

        validation_history = (
            accepted_execution_history
            if accepted_execution_history is not None
            else execution_history
        )

        logger.debug(
            "\n=== SQL CPMS DEBUG ===\n"
            "Result type: %s",
            type(result)
        )

        # Extract answer and execution steps.
        if isinstance(result, dict):
            sql_answer = (
                result.get("output")
                or result.get("answer")
                or result.get("result")
            )

            intermediate_steps = (
                result.get("intermediate_steps") or []
            )

            reported_sql_executed = result.get(
                "sql_executed"
            )

        elif isinstance(result, str):
            sql_answer = result
            intermediate_steps = []
            reported_sql_executed = None

        else:
            sql_answer = (
                str(result)
                if result is not None
                else None
            )
            intermediate_steps = []
            reported_sql_executed = None

        if not sql_answer:
            sql_answer = (
                "The SQL Agent did not return an answer."
            )

        # Extract all executed SQL queries.
        sources = []

        for action, observation in intermediate_steps:

            if action.tool != "sql_db_query":
                continue

            tool_input = action.tool_input

            if isinstance(tool_input, dict):
                sql_query = (
                    tool_input.get("query") or ""
                )
            else:
                sql_query = str(tool_input or "")

            sql_result = str(
                observation
                if observation is not None
                else ""
            )

            sources.append({
                "type": "sql_database",
                "database": "CPMS",
                "query": sql_query,
                "result": sql_result,
            })

        # Detect unsuccessful SQL executions.
        def is_successful_sql(source):

            query = source.get("query") or ""
            observation = source.get("result") or ""

            if not query.strip():
                return False

            if not observation.strip():
                return False

            error_patterns = [
                r"^\s*Error:",
                r"sqlite3\.\w*Error",
                r"sqlalchemy\.exc\.",
                r"no such column:",
                r"no such table:",
                r"syntax error",
                r"database is locked",
                r"RESULT TRUNCATED",
                r"OUTPUT TRUNCATED",
            ]

            return not any(
                re.search(
                    pattern,
                    observation,
                    flags=re.IGNORECASE | re.MULTILINE,
                )
                for pattern in error_patterns
            )

        successful_sql_sources = [
            source
            for source in sources
            if is_successful_sql(source)
        ]

        # Verify execution from actual tool observations.
        sql_executed = bool(successful_sql_sources)

        # Respect an explicit failure reported by SQLAgent.
        if reported_sql_executed is False:
            sql_executed = False
            successful_sql_sources = []

        # Select the latest successful query.
        sql_query = (
            successful_sql_sources[-1]["query"]
            if successful_sql_sources
            else ""
        )

        # Build SQL evidence for ReflectionAgent.
        sql_context = "\n\n".join(
            f"Database: {source['database']}\n"
            f"SQL: {source['query']}\n"
            f"Result: {source['result']}"
            for source in successful_sql_sources
        )

        # Grade evidence using the ORIGINAL question.
        semantic_context = self.cpms_semantic_selector.get_context(
            question=original_question,
            sql_query=sql_query,
            canonical_concepts=canonical_concepts,
        )

        logger.debug(
            "\n=== CPMS POST-SQL SEMANTIC CONTEXT ===\n"
            "%s\n"
            "=== END CPMS POST-SQL SEMANTIC CONTEXT ===",
            semantic_context[:5000]
        )

        context_grade = self.reflection_agent.grade_context(
            question=original_question,
            sql_context=sql_context,
            sql_query=sql_query,
            semantic_context=semantic_context,
            sql_executed=sql_executed,
            proposed_answer=sql_answer,
            execution_history=validation_history,
        )

        # Capture detailed Reflection Agent validation.
        validation_result = (
            self.reflection_agent.last_validation_result
        )

        # Do not treat unsuccessful execution as evidence.
        if not sql_executed:
            context_grade = "NONE"

        # Preserve source structure when no SQL was executed.
        if not sources:
            sources = [{
                "type": "sql_database",
                "database": "CPMS",
                "query": None,
                "result": None,
            }]

        logger.debug(
            "\n=== SQL CPMS VALIDATION ===\n"
            "SQL ANSWER: %s\n"
            "SQL SOURCES: %s\n"
            "SQL EXECUTED: %s\n"
            "SUCCESSFUL SQL SOURCES: %s\n"
            "SQL QUERY: %s\n"
            "SQL CONTEXT: %s",
            sql_answer,
            sources,
            sql_executed,
            len(successful_sql_sources),
            sql_query,
            sql_context[:3000]
        )

        logger.info(
            "CPMS SQL context grade: %s",
            context_grade
        )

        # Control publication of the answer.
        if context_grade == "FULL":
            final_answer = sql_answer

        elif context_grade == "PARTIAL":
            final_answer = (
                "The database query was executed, but the "
                "Reflection Agent identified limitations "
                "in the supporting evidence or answer. "
                "A fully verified answer is not available."
            )

        else:
            final_answer = (
                "The available database evidence is insufficient "
                "to provide a verified answer."
            )

        return {
            # Existing RAG outputs
            "sql_result": sql_answer,
            "answer": final_answer,
            "sources": sources,
            "context_grade": context_grade,

            # Structured information retrieval evaluation
            "sql_query": sql_query,
            "sql_executed": sql_executed,
            "sql_context": sql_context,

            # SQL execution histories
            "sql_execution_history": validation_history or [],
            "sql_full_execution_history": execution_history or [],
            "sql_accepted_execution_history": (
                accepted_execution_history or []
            ),

            # Semantic context retrieval evaluation
            "semantic_context": semantic_context,
            "pre_sql_semantic_context": pre_sql_semantic_context,
            "post_sql_semantic_context": semantic_context,

            # Reflexive validation evaluation
            "sql_answer": sql_answer,
            "sql_validation_result": validation_result,

            # Final response evaluation
            "answer_published": context_grade == "FULL",
        }


    def choose_source(self, state: AgentState):
        question = state.get(
            "expanded_question"
        ) or state["question"]

        response = self.router_llm.invoke([
            SystemMessage(content=SUPERVISOR_ROUTING_PROMPT),
            HumanMessage(content=question)
        ])

        route = response.content.strip().lower()

        valid_routes = {
            "sql_bpor",
            "sql_cpms",
            "website",
        }

        logger.info(
            "Supervisor selected route: %s",
            route
        )

        if route not in {"sql_bpor", "sql_cpms", "website"}:
            raise ValueError(
            f"Invalid Supervisor route: {route}"
        )

        
        return {
            "route": route,
            "current_question": question,
            "retry_count": 0,
        }

    def route_after_question(self, state: AgentState):
        return state["route"]

    def sql_answer(self, state: AgentState):
        result = self.sql_agent.answer(
            state["current_question"]
        )

        return {
            "answer": result["answer"],
            "sources": ["sql_database"],
            "context_grade": "SQL",
        }

    def retrieve_context(self, state: AgentState):
        question = state["current_question"]

        website_docs = self.website_agent.retrieve(question)

        website_context = self.website_agent.format_docs(website_docs)


        logger.debug(
            "\n=== WEBSITE DOCS RETRIEVED ===\n"
            "Total documents retrieved: %s",
            len(website_docs)
        )

        for doc in website_docs:
            logger.debug(
                "\nMetadata: %s\n"
                "Content preview: %s\n%s",
                doc.metadata,
                doc.page_content[:300],
                "-" * 60
            )

        return {
            "website_docs": website_docs,
            "website_context": website_context,
        }

    def grade_context(self, state: AgentState):
        grade = self.reflection_agent.grade_context(
            question=state["current_question"],
            website_context=state["website_context"],
            dataset_context=state["dataset_context"],
        )

        return {
            "context_grade": grade,
        }

    def route_after_grading(self, state: AgentState):
        grade = state["context_grade"]

        if grade in ["FULL", "PARTIAL"]:
            return "generate"

        if state["retry_count"] < state["max_retries"]:
            return "rewrite"

        return "fallback"

    def rewrite_question(self, state: AgentState):
        rewritten = self.reflection_agent.rewrite_question(
            state["current_question"]
        )

        return {
            "current_question": rewritten,
            "retry_count": state["retry_count"] + 1,
        }

    def generate_answer(self, state: AgentState):

        # Get the actual contexts from the LangGraph state
        website_context = state["website_context"]
        dataset_context = state["dataset_context"]

        answer = self.answer_agent.generate(
            question=state["current_question"],
            website_context=state["website_context"],
            dataset_context=state["dataset_context"],
            context_grade=state["context_grade"],
        )

        # Preserve the contexts actually passed to the Answer Agent
        contexts = []

        if website_context.strip():
            contexts.append(website_context)

        if dataset_context.strip():
            contexts.append(dataset_context)

        evaluation_record = {
            "question_id": state.get("question_id"),
#            "question": state.get(
#                "original_question",
#                state["current_question"]
#            ),
            "question": state["original_question"],
            "processed_question":  state["current_question"],
            "question_type": state.get("question_type"),
            "generated_answer": answer,
            "retrieved_contexts": contexts,
            "website_context": website_context,
            "dataset_context": dataset_context,
            "context_grade": state["context_grade"],
        }

        # Save only during evaluation runs
        if state.get("evaluation_mode", False):

            logger.debug(
                "\n=== EVALUATION RECORD ===\n"
                "Original question: %r\n"
                "Current question: %r",
                state["original_question"],
                state["current_question"]
            )

            logger.info("Saving evaluation record...")

            save_evaluation_record(evaluation_record)

            logger.info("Evaluation record saved successfully.")

        logger.debug(
            "\n=== ANSWER AGENT DEBUG ===\n"
            "Original question: %s\n"
            "Expanded question: %s\n"
            "Current question: %s\n"
            "Processed question: %s\n"
            "Evaluation mode: %s\n"
            "Question ID: %s\n"
            "Question type: %s",
            state.get("question"),
            state.get("expanded_question"),
            state.get("current_question"),
            state.get("processed_question"),
            state.get("evaluation_mode"),
            state.get("question_id"),
            state.get("question_type")
        )

        return {
            "answer": answer,
            "sources": state["website_docs"] + state["dataset_docs"]
        } 

    def answer(
        self,
        question: str,
        expanded_question: str | None = None,
        evaluation_mode: bool = False,
        question_id: str | None = None,
        question_type: str | None = None,
        normalisation_result=None,
    ):

        normalisation_result = normalisation_result or {}

        expanded_question = (
            expanded_question
            or normalisation_result.get("expanded_query")
            or question
        )

        return self.graph.invoke(
            {
                "question": question,
                "original_question": question,
                "expanded_question": expanded_question,
                "current_question": expanded_question,

                # Semantic Normalisation metadata
                "canonical_concepts": normalisation_result.get(
                    "canonical_concepts", []
                ),
                "protected_entities": normalisation_result.get(
                    "protected_entities", []
                ),
                "semantic_expansions": normalisation_result.get(
                    "expansions", []
                ),
                "ambiguous_terms": normalisation_result.get(
                    "ambiguous_terms", []
                ),
                "related_terms": normalisation_result.get(
                    "related_terms", []
                ),
                "bpor_terminology_matches": normalisation_result.get(
                    "bpor_terminology_matches", []
                ),
                "semantic_context": "",

                # SQL validation metadata
                "question_intents": [],
                "sql_execution_history": [],
                "sql_validation_result": {},

                "sql_full_execution_history": [],
                "sql_accepted_execution_history": [],

                # Structured information retrieval evaluation
                "sql_query": "",
                "sql_executed": None,
                "sql_context": "",

                # Semantic context retrieval evaluation
                "pre_sql_semantic_context": "",
                "post_sql_semantic_context": "",

                # Reflexive validation and response evaluation
                "sql_answer": None,
                "answer_published": None,

                "route": None,
                "website_docs": [],
                "dataset_docs": [],
                "sql_result": None,
                "website_context": "",
                "dataset_context": "",
                "context_grade": None,
                "retry_count": 0,
                "max_retries": 2,
                "answer": None,
                "sources": [],
                "evaluation_mode": evaluation_mode,
                "question_id": question_id,
                "question_type": question_type,
            }
        )