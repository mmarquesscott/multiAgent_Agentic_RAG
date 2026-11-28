from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.agents.sql_agent import SQLAgent
from src.agents.website_rag_agent import WebsiteRAGAgent
from src.agents.reflection_agent import ReflectionAgent
from src.agents.answer_agent import AnswerAgent
from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from dotenv import load_dotenv
from src.scraping.constants import ACRONYM_MAP
import json
import re
from src.domain.document_chunk import DocumentChunk
from src.utils.logging_config import setup_logging

import inspect

import logging

logger = logging.getLogger(__name__)


load_dotenv()

def load_website_chunks(path="./data/website_chunks.json"):

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return [
        DocumentChunk(
            content=item["content"],
            chunk_id=item["chunk_id"],
            source=item["source"],
            page_number=item["page_number"],
            chunk_index=item["chunk_index"],
            metadata=item.get("metadata", {}),
        )
        for item in data
    ]

def create_rag_agent():

    logger.info(
        "Loading Multi-Agent Agentic RAG chatbot..."
    )
    
    # Dense retrievers - Chroma
    website_dense_retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
        k=3,                
    )
    
    # Sparse retrievers - BM25
    website_chunks = load_website_chunks()
    website_sparse_retriever = BM25LangChainRetriever(
        chunks=website_chunks,
        top_k=3
    )

    logger.info("Loading hybrid retriever...")

    website_retriever = HybridRetriever(
        dense_retriever=website_dense_retriever,
        sparse_retriever=website_sparse_retriever,
        dense_weight=0.6,
        sparse_weight=0.4,
        top_k=3
    )

    #connecting to CPMS database
    cpms_agent = SQLAgent(
    database_name="CPMS_RAG"
)

    #connecting to BPoR database
    bpor_agent = SQLAgent(
        database_name="BPoR"
    )

    agent = MultiAgentRAGGraph(
        sql_agent_bpor=bpor_agent,
        sql_agent_cpms=cpms_agent,        
        website_agent=WebsiteRAGAgent(website_retriever),
        reflection_agent=ReflectionAgent(),
        answer_agent=AnswerAgent(),
    )

    return agent

def main():

    log_file = setup_logging()

    print(f"Log file: {log_file}")

    logger.debug(
        "\n=== MULTI-AGENT RAG GRAPH DIAGNOSTICS ===\n"
        "MultiAgentRAGGraph loaded from: %s\n"
        "Answer method signature: %s",
        inspect.getfile(MultiAgentRAGGraph),
        inspect.signature(MultiAgentRAGGraph.answer)
    )

    agent = create_rag_agent()

    normalizer = SemanticQueryExpander(
    terminology=DOMAIN_TERMINOLOGY
    )

    while True:
        question = input("\nAsk a question or type 'quit' to exit: ")

        if question.lower().strip() == "quit":
            print("Goodbye!")
            break

        query_info = normalizer.expand(question)

        original_question = query_info["original_query"]
        expanded_question = query_info["expanded_query"]

        logger.debug(
            "\n=== SEMANTIC QUERY NORMALISATION ===\n"
            "Original query: %s\n"
            "Normalized query: %s",
            original_question,
            expanded_question
        )

        result = agent.answer(
            question=original_question,
            expanded_question=expanded_question,
            evaluation_mode=False,
            normalisation_result=query_info,
        )

        logger.debug(
            "\n=== SUPERVISOR GRAPH STATE ===\n"
            "Canonical concepts: %s\n"
            "Protected entities: %s\n"
            "Semantic expansions: %s\n"
            "Rewritten question: %s",
            result.get("canonical_concepts", []),
            result.get("protected_entities", []),
            result.get("semantic_expansions", []),
            result.get("current_question")
        )

        # Final answer
        answer = result.get("answer", "No answer returned.")

        print("\nANSWER")
        print(answer)

        logger.info(
            "\n=== FINAL ANSWER ===\n"
            "%s\n"
            "=== END FINAL ANSWER ===",
            answer
        )

        # Selected route
        print("\nROUTE")
        print(result.get("route"))

        logger.info(
            "Final route: %s",
            result.get("route")
        )

        # Context grade
        print("\nCONTEXT GRADE")
        print(result.get("context_grade"))

        logger.info(
            "Final context grade: %s",
            result.get("context_grade")
        )

        # Retrieved sources
        sources = result.get("sources", [])

        logger.debug(
            "\n=== FINAL ANSWER SOURCES ===\n"
            "Total sources: %s",
            len(sources)
        )

        if not sources:
            logger.debug("No sources returned.")
        else:
            for source in sources:
                if hasattr(source, "metadata"):
                    logger.debug(
                        "Source: %s",
                        source.metadata.get("source")
                    )
                else:
                    logger.debug("Source: %s", source)

        logger.debug("=== END FINAL ANSWER SOURCES ===")


if __name__ == "__main__":
    main()