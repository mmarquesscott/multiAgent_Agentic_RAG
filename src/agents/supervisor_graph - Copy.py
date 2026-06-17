from typing import TypedDict, Optional, Literal
import re

from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    question: str
    current_question: str
    route: Optional[str]

    website_docs: list
    dataset_docs: list
    sql_result: Optional[str]

    website_context: str
    dataset_context: str

    context_grade: Optional[str]
    retry_count: int
    max_retries: int

    answer: Optional[str]
    sources: list

class MultiAgentRAGGraph:
    def __init__(
        self,
        exact_lookup_agent,
        sql_agent,
        website_agent,
        dataset_agent,
        reflection_agent,
        answer_agent,
    ):
        self.exact_lookup_agent = exact_lookup_agent
        self.sql_agent = sql_agent
        self.website_agent = website_agent
        self.dataset_agent = dataset_agent
        self.reflection_agent = reflection_agent
        self.answer_agent = answer_agent

        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)

        graph.add_node("route_question", self.route_question)
        graph.add_node("exact_lookup", self.exact_lookup)
        graph.add_node("sql_answer", self.sql_answer)
        graph.add_node("retrieve_context", self.retrieve_context)
        graph.add_node("grade_context", self.grade_context)
        graph.add_node("rewrite_question", self.rewrite_question)
        graph.add_node("generate_answer", self.generate_answer)

        graph.add_edge(START, "route_question")

        graph.add_conditional_edges(
            "route_question",
            self.route_after_question,
            {
                "exact_lookup": "exact_lookup",
                "sql": "sql_answer",
                "rag": "retrieve_context",
            },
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
        graph.add_edge("exact_lookup", END)
        graph.add_edge("sql_answer", END)
        graph.add_edge("generate_answer", END)

        return graph.compile()
    
    def detect_isrctn(self, question: str):
        match = re.search(r"ISRCTN\d{8}", question.upper())
        return match.group() if match else None

    def looks_structured(self, question: str) -> bool:
        q = question.lower()

        keywords = [
            "how many",
            "count",
            "number of",
            "list all",
            "average",
            "maximum",
            "minimum",
            "funded by",
            "recruiting",
            "group by",
        ]

        return any(k in q for k in keywords)

    def route_question(self, state: AgentState):
        question = state["question"]

        if self.detect_isrctn(question):
            route = "exact_lookup"
        elif self.looks_structured(question):
            route = "sql"
        else:
            route = "rag"

        return {
            "route": route,
            "current_question": question,
            "retry_count": 0,
        }

    def route_after_question(self, state: AgentState):
        return state["route"]

    def exact_lookup(self, state: AgentState):
        result = self.exact_lookup_agent.answer(
            question=state["question"]
        )

        return {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "context_grade": "EXACT_LOOKUP",
        }

    def sql_answer(self, state: AgentState):
        result = self.sql_agent.answer(
            state["question"]
        )

        return {
            "answer": result["answer"],
            "sources": ["sql_database"],
            "context_grade": "SQL",
        }

    def retrieve_context(self, state: AgentState):
        question = state["current_question"]

        website_docs = self.website_agent.retrieve(question)
        dataset_docs = self.dataset_agent.retrieve(question)

        website_context = self.website_agent.format_docs(website_docs)
        dataset_context = self.dataset_agent.format_docs(dataset_docs)

        return {
            "website_docs": website_docs,
            "dataset_docs": dataset_docs,
            "website_context": website_context,
            "dataset_context": dataset_context,
        }

    def grade_context(self, state: AgentState):
        grade = self.reflection_agent.grade_context(
            question=state["question"],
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
            state["question"]
        )

        return {
            "current_question": rewritten,
            "retry_count": state["retry_count"] + 1,
        }

    def generate_answer(self, state: AgentState):
        answer = self.answer_agent.generate(
            question=state["question"],
            website_context=state["website_context"],
            dataset_context=state["dataset_context"],
            context_grade=state["context_grade"],
        )

        return {
            "answer": answer,
            "sources": state["website_docs"] + state["dataset_docs"],
        } 

    def answer(self, question: str):
        return self.graph.invoke(
            {
                "question": question,
                "current_question": question,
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
            }
        )  