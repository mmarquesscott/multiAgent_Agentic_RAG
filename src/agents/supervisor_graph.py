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

from src.utils.question_intent_identifier import QuestionIntentIdentifier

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
    cpms_terminology_matches: List[Dict[str, Any]]
    question_intent_context: NotRequired[Dict[str, Any]]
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
    answer_verified: NotRequired[bool | None]

    # Corrective reflection tracking (not activated yet)
    reflection_retry_count: NotRequired[int]
    max_reflection_retries: NotRequired[int]
    correction_action: NotRequired[str | None]
    correction_feedback: NotRequired[dict | None]
    reflection_history: NotRequired[list[dict[str, Any]]]
    sql_correction_history: NotRequired[list[dict[str, Any]]]
    sql_cycle_assessments: NotRequired[list[dict[str, Any]]]
    total_corrective_seconds: NotRequired[float | None]
    initial_candidate_answer: NotRequired[str | None]
    final_candidate_answer: NotRequired[str | None]
    initial_sql_query: NotRequired[str | None]
    initial_context_grade: NotRequired[str | None]
    correction_termination_reason: NotRequired[str | None]

class MultiAgentRAGGraph:
    def __init__(
        self,
        sql_agent_bpor,
        sql_agent_cpms,
        website_agent,
        reflection_agent,
        answer_agent,
        sql_answer_correction_agent=None,
    ):
        self.sql_agent_bpor = sql_agent_bpor
        self.sql_agent_cpms = sql_agent_cpms
        self.website_agent = website_agent
        self.reflection_agent = reflection_agent
        self.answer_agent = answer_agent
        self.sql_answer_correction_agent = sql_answer_correction_agent
        self.router_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        self.question_intent_identifier = QuestionIntentIdentifier()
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
        graph.add_edge("sql_cpms", END)
        graph.add_edge("sql_bpor", END)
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

    @staticmethod
    def _is_successful_sql(source):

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

    def _validated_sql_sources(self, sources, reported_sql_executed):
        if reported_sql_executed is False:
            return []
        return [source for source in sources if self._is_successful_sql(source)]

    @staticmethod
    def _publication_decision(sql_answer, context_grade, sql_executed):
        if sql_executed is not True or context_grade not in ("FULL", "PARTIAL", "NONE"):
            context_grade = "NONE"
        if context_grade == "FULL":
            if isinstance(sql_answer, str) and sql_answer.strip():
                return context_grade, sql_answer, True
            context_grade = "PARTIAL"
        if context_grade == "PARTIAL":
            return context_grade, (
                "The database query was executed, but the Reflection Agent identified "
                "limitations in the supporting evidence or answer. "
                "A fully verified answer is not available."
            ), False
        return context_grade, (
            "The available database evidence is insufficient to provide a verified answer."
        ), False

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

        # Bind the original intent to every corrective cycle.
        from copy import deepcopy
        from src.utils.sql_corrective_execution import run_corrective_execution

        assessments = []

        def execute_sql(_original, context, feedback):
            kwargs = dict(question=question, semantic_context=context)
            if feedback is not None:
                kwargs["correction_feedback"] = feedback
            return self.sql_agent_bpor.answer(**kwargs)

        def reflect(_original, result):
            query = result.get("final_sql_query") or ""
            history = result.get("accepted_execution_history") or []
            sources = [dict(type="sql_database", database="BPoR",
                            query=r.get("query"), result=r.get("result"))
                       for r in history if r.get("sql_executed") is True]
            evidence = "\n\n".join(
                f"Database: BPoR\nSQL: {r['query']}\nResult: {r['result']}"
                for r in sources)
            context = self.bpor_semantic_selector.get_context(
                question=original_question, sql_query=query,
                canonical_concepts=canonical_concepts,
                bpor_terminology_matches=bpor_terminology_matches,
            )
            question_intents = self._identify_bpor_question_intents(
                question=original_question, sql_query=query,
                terminology_matches=bpor_terminology_matches,
            )
            self.reflection_agent.last_validation_result = {}
            try:
                grade = self.reflection_agent.grade_context(
                    question=original_question, sql_context=evidence,
                    sql_query=query, semantic_context=context,
                    sql_executed=result.get("sql_executed") is True,
                    proposed_answer=result.get("answer") or "",
                    question_intents=question_intents,
                    execution_history=history,
                )
            except Exception:
                assessments.append(dict(context=context, evidence=evidence, sources=sources,
                    validation=deepcopy(self.reflection_agent.last_validation_result)))
                raise
            snapshot = deepcopy(self.reflection_agent.last_validation_result)
            if not isinstance(snapshot, dict) or snapshot.get("context_grade") != grade:
                snapshot = {"context_grade": "NONE"}
            assessments.append(dict(context=context, evidence=evidence,
                                    sources=sources, validation=deepcopy(snapshot),
                                    question_intents=deepcopy(question_intents)))
            return snapshot

        correction_agent = getattr(self, "sql_answer_correction_agent", None)

        def regenerate_answer(_original, result, feedback):
            if not assessments:
                raise ValueError("Missing post-execution semantic context")
            return correction_agent.regenerate(
                question=original_question,
                sql_result=result,
                correction_feedback=feedback,
                semantic_context=assessments[-1]["context"],
            )

        outcome = run_corrective_execution(
            question=original_question, database="BPoR",
            semantic_context=pre_sql_semantic_context,
            execute_sql=execute_sql, reflect=reflect,
            regenerate_answer=regenerate_answer if correction_agent is not None else None,
            max_retries=state.get("max_reflection_retries", 2),
        )
        cycles = outcome["cycles"]
        last = cycles[-1] if cycles else {}
        result = last.get("result", {})
        assessment = assessments[-1] if "validation" in last and assessments else {}
        validation = last.get("validation", {})
        executed = result.get("sql_executed") is True
        grade = validation.get("context_grade", "NONE")
        accepted = (
            outcome["accepted"] is True
            and outcome["correction_action"] == "ACCEPT"
            and result.get("answer_verified") is True
        )
        if not accepted and grade == "FULL":
            grade = "PARTIAL"
        grade, answer, published = self._publication_decision(
            outcome["answer"] if accepted else None, grade, executed)
        if not accepted:
            published = False
            if outcome["correction_action"] == "REQUEST_CLARIFICATION":
                answer = "Please clarify the intended business definition or requested study population before I can provide a verified answer."
        initial = cycles[0] if cycles else {}
        return {
            "question_intents": assessment.get("question_intents", []),
            "sql_result": result.get("answer"), "answer": answer,
            "sources": assessment.get("sources", []) if published else [],
            "context_grade": grade, "sql_query": result.get("final_sql_query") or "",
            "sql_executed": executed, "sql_context": assessment.get("evidence", ""),
            "sql_execution_history": result.get("accepted_execution_history") or [],
            "sql_full_execution_history": result.get("execution_history") or [],
            "sql_accepted_execution_history": result.get("accepted_execution_history") or [],
            "semantic_context": assessment.get("context", pre_sql_semantic_context),
            "pre_sql_semantic_context": pre_sql_semantic_context,
            "post_sql_semantic_context": assessment.get("context", ""),
            "sql_answer": result.get("answer"), "sql_validation_result": validation,
            "answer_published": published,
            "answer_verified": published,
            "reflection_retry_count": outcome["reflection_retry_count"],
            "max_reflection_retries": outcome["max_reflection_retries"],
            "correction_action": outcome["correction_action"],
            "correction_feedback": last.get("feedback"),
            "reflection_history": [c.get("validation", {}) for c in cycles],
            "sql_correction_history": cycles,
            "sql_cycle_assessments": deepcopy(assessments),
            "total_corrective_seconds": outcome.get("total_corrective_seconds"),
            "initial_candidate_answer": initial.get("result", {}).get("answer"),
            "final_candidate_answer": result.get("answer"),
            "initial_sql_query": initial.get("result", {}).get("final_sql_query"),
            "initial_context_grade": initial.get("validation", {}).get("context_grade"),
            "correction_termination_reason": outcome["correction_termination_reason"],
        }


    def run_sql_cpms(self, state):
        """Execute a question against the CPMS database."""

        original_question = state["question"]

        question = (
            state.get("expanded_question")
            or original_question
        )

        canonical_concepts = state.get("canonical_concepts", [])
        cpms_terminology_matches = state.get("cpms_terminology_matches", [])
        question_intent_context = self.question_intent_identifier.identify(
            question=original_question,
            database="CPMS",
            normalized_question=question,
            canonical_concepts=canonical_concepts,
            cpms_terminology_matches=cpms_terminology_matches,
        )
        question_intents = question_intent_context.get("confirmed_intents", [])
        logger.debug("CPMS terminology matches: %s", json.dumps(cpms_terminology_matches, ensure_ascii=False))
        logger.debug("CPMS intent context: %s", json.dumps(question_intent_context, ensure_ascii=False))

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
                intent_context=question_intent_context,
                cpms_terminology_matches=cpms_terminology_matches,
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

        # Bind the original intent to every corrective cycle.
        from copy import deepcopy
        from src.utils.sql_corrective_execution import run_corrective_execution

        assessments = []

        def execute_sql(_original, context, feedback):
            kwargs = dict(question=question, semantic_context=context)
            if feedback is not None:
                kwargs["correction_feedback"] = feedback
            return self.sql_agent_cpms.answer(**kwargs)

        def reflect(_original, result):
            query = result.get("final_sql_query") or ""
            history = result.get("accepted_execution_history") or []
            sources = [dict(type="sql_database", database="CPMS",
                            query=r.get("query"), result=r.get("result"))
                       for r in history if r.get("sql_executed") is True]
            evidence = "\n\n".join(
                f"Database: CPMS\nSQL: {r['query']}\nResult: {r['result']}"
                for r in sources)
            context = self.cpms_semantic_selector.get_context(
                question=original_question, sql_query=query,
                canonical_concepts=canonical_concepts,
                intent_context=question_intent_context,
                cpms_terminology_matches=cpms_terminology_matches,
            )
            self.reflection_agent.last_validation_result = {}
            try:
                grade = self.reflection_agent.grade_context(
                    question=original_question, sql_context=evidence,
                    sql_query=query, semantic_context=context,
                    sql_executed=result.get("sql_executed") is True,
                    proposed_answer=result.get("answer") or "",
                    question_intents=question_intent_context,
                    execution_history=history,
                )
            except Exception:
                assessments.append(dict(context=context, evidence=evidence, sources=sources,
                    validation=deepcopy(self.reflection_agent.last_validation_result)))
                raise
            snapshot = deepcopy(self.reflection_agent.last_validation_result)
            if not isinstance(snapshot, dict) or snapshot.get("context_grade") != grade:
                snapshot = {"context_grade": "NONE"}
            assessments.append(dict(context=context, evidence=evidence,
                                    sources=sources, validation=deepcopy(snapshot)))
            return snapshot

        correction_agent = getattr(self, "sql_answer_correction_agent", None)

        def regenerate_answer(_original, result, feedback):
            if not assessments:
                raise ValueError("Missing post-execution semantic context")
            return correction_agent.regenerate(
                question=original_question,
                sql_result=result,
                correction_feedback=feedback,
                semantic_context=assessments[-1]["context"],
            )

        outcome = run_corrective_execution(
            question=original_question, database="CPMS_RAG",
            semantic_context=pre_sql_semantic_context,
            execute_sql=execute_sql, reflect=reflect,
            regenerate_answer=regenerate_answer if correction_agent is not None else None,
            max_retries=state.get("max_reflection_retries", 2),
        )
        cycles = outcome["cycles"]
        last = cycles[-1] if cycles else {}
        result = last.get("result", {})
        assessment = assessments[-1] if "validation" in last and assessments else {}
        validation = last.get("validation", {})
        executed = result.get("sql_executed") is True
        grade = validation.get("context_grade", "NONE")
        accepted = (
            outcome["accepted"] is True
            and outcome["correction_action"] == "ACCEPT"
            and result.get("answer_verified") is True
        )
        if not accepted and grade == "FULL":
            grade = "PARTIAL"
        grade, answer, published = self._publication_decision(
            outcome["answer"] if accepted else None, grade, executed)
        if not accepted:
            published = False
            if outcome["correction_action"] == "REQUEST_CLARIFICATION":
                answer = "Please clarify the intended business definition or specialty assignment scope before I can provide a verified answer."
        initial = cycles[0] if cycles else {}
        return {
            "question_intent_context": question_intent_context,
            "question_intents": question_intents,
            "sql_result": result.get("answer"), "answer": answer,
            "sources": assessment.get("sources", []) if published else [],
            "context_grade": grade, "sql_query": result.get("final_sql_query") or "",
            "sql_executed": executed, "sql_context": assessment.get("evidence", ""),
            "sql_execution_history": result.get("accepted_execution_history") or [],
            "sql_full_execution_history": result.get("execution_history") or [],
            "sql_accepted_execution_history": result.get("accepted_execution_history") or [],
            "semantic_context": assessment.get("context", pre_sql_semantic_context),
            "pre_sql_semantic_context": pre_sql_semantic_context,
            "post_sql_semantic_context": assessment.get("context", ""),
            "sql_answer": result.get("answer"), "sql_validation_result": validation,
            "answer_published": published,
            "answer_verified": published,
            "reflection_retry_count": outcome["reflection_retry_count"],
            "max_reflection_retries": outcome["max_reflection_retries"],
            "correction_action": outcome["correction_action"],
            "correction_feedback": last.get("feedback"),
            "reflection_history": [c.get("validation", {}) for c in cycles],
            "sql_correction_history": cycles,
            "sql_cycle_assessments": deepcopy(assessments),
            "total_corrective_seconds": outcome.get("total_corrective_seconds"),
            "initial_candidate_answer": initial.get("result", {}).get("answer"),
            "final_candidate_answer": result.get("answer"),
            "initial_sql_query": initial.get("result", {}).get("final_sql_query"),
            "initial_context_grade": initial.get("validation", {}).get("context_grade"),
            "correction_termination_reason": outcome["correction_termination_reason"],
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


    def _sql_evaluation_record(self, state, experiment_id, elapsed):
        """Build an independent research record from the completed graph state."""
        from hashlib import sha256
        from uuid import uuid4

        database = "CPMS_RAG" if state["route"] == "sql_cpms" else "BPoR"
        agent = self.sql_agent_cpms if database == "CPMS_RAG" else self.sql_agent_bpor

        def scalar(obj, name):
            value = getattr(obj, name, None)
            return value if type(value) in (str, int, float, bool) else None

        def model(obj):
            llm = getattr(obj, "llm", None)
            return scalar(llm, "model_name") or scalar(llm, "model")

        layer = getattr(agent, "semantic_layer", None)
        layer_hash = None
        if isinstance(layer, dict):
            layer_hash = sha256(json.dumps(layer, sort_keys=True,
                ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        config = {
            "sql_model": model(agent),
            "reflection_model": model(self.reflection_agent),
            "router_model": scalar(self.router_llm, "model_name"),
            "answer_correction_model": model(getattr(self, "sql_answer_correction_agent", None)),
            "max_context_chars": scalar(self.reflection_agent, "max_context_chars"),
            "enable_context_optimisation": scalar(self.reflection_agent, "enable_context_optimisation"),
            "max_reflection_retries": state.get("max_reflection_retries"),
            "sql_max_iterations": scalar(getattr(agent, "agent", None), "max_iterations"),
            "sql_max_execution_time": scalar(getattr(agent, "agent", None), "max_execution_time"),
            "semantic_layer_version": layer.get("version") if isinstance(layer, dict) else None,
            "semantic_layer_sha256": layer_hash,
            "database_filename": getattr(agent, "db_path", None).name
                if isinstance(getattr(agent, "db_path", None), Path) else None,
        }
        cycles = state.get("sql_correction_history") or []
        initial = cycles[0].get("result", {}) if cycles else {}
        final = cycles[-1].get("result", {}) if cycles else {}
        fields = (
            "question_id", "question_type", "question", "original_question",
            "expanded_question", "current_question", "route", "canonical_concepts",
            "protected_entities", "semantic_expansions", "ambiguous_terms", "related_terms",
            "bpor_terminology_matches", "cpms_terminology_matches", "question_intents",
            "question_intent_context", "semantic_context", "pre_sql_semantic_context",
            "post_sql_semantic_context", "initial_sql_query", "sql_query", "sql_executed",
            "sql_context", "initial_candidate_answer", "final_candidate_answer",
            "initial_context_grade", "context_grade", "sql_validation_result",
            "sql_execution_history", "sql_full_execution_history", "sql_accepted_execution_history",
            "sql_correction_history", "reflection_history", "sql_cycle_assessments",
            "reflection_retry_count", "max_reflection_retries", "correction_action",
            "correction_feedback", "correction_termination_reason", "answer_published",
            "answer_verified", "total_corrective_seconds",
        )
        record = {key: state.get(key) for key in fields}
        record.update(
            schema_version=1, run_id=uuid4().hex, experiment_id=experiment_id,
            database=database, configuration=config,
            initial_sql_result=initial.get("final_sql_result"),
            final_sql_result=final.get("final_sql_result"),
            final_sql_query=state.get("sql_query"),
            published_answer=state.get("answer") if state.get("answer_published") is True else None,
            generated_answer=state.get("answer"),
            total_response_seconds=elapsed,
            actual_token_usage=None,
        )
        return record

    def answer(
        self,
        question: str,
        expanded_question: str | None = None,
        evaluation_mode: bool = False,
        question_id: str | None = None,
        question_type: str | None = None,
        normalisation_result=None,
        experiment_id: str | None = None,
    ):

        normalisation_result = normalisation_result or {}

        expanded_question = (
            expanded_question
            or normalisation_result.get("expanded_query")
            or question
        )

        from time import perf_counter
        started = perf_counter()
        result = self.graph.invoke(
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
                "cpms_terminology_matches": normalisation_result.get("cpms_terminology_matches", []),
                "question_intent_context": {},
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
                "answer_verified": None,

                # Per-question corrective reflection state
                "reflection_retry_count": 0,
                "max_reflection_retries": 2,
                "correction_action": None,
                "correction_feedback": None,
                "reflection_history": [],
                "sql_correction_history": [],
                "sql_cycle_assessments": [],
                "total_corrective_seconds": None,
                "initial_candidate_answer": None,
                "final_candidate_answer": None,
                "initial_sql_query": None,
                "initial_context_grade": None,
                "correction_termination_reason": None,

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
        if evaluation_mode and result.get("route") in ("sql_cpms", "sql_bpor"):
            record = self._sql_evaluation_record(result, experiment_id, perf_counter() - started)
            result["evaluation_record"] = save_evaluation_record(record)
        return result
