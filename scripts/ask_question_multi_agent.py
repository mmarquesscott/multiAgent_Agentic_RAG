from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.agents.sql_agent import SQLAgent
from src.agents.website_rag_agent import WebsiteRAGAgent
from src.agents.reflection_agent import ReflectionAgent
from src.agents.answer_agent import AnswerAgent
from src.agents.sql_answer_correction_agent import SQLAnswerCorrectionAgent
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

def create_rag_agent(
    website_chunks_path="./data/website_chunks.json",
    chroma_persist_directory="./data/chroma_db"
):

    logger.info(
        "Loading Multi-Agent Agentic RAG chatbot..."
    )
    
    # Dense retrievers - Chroma
    website_dense_retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory=str(chroma_persist_directory),
        embedding_model="text-embedding-3-small",
        k=20,
        search_type="similarity"
    )

    sample = website_dense_retriever.vector_store.get(
        limit=3,
        include=["metadatas"]
    )

    collection = website_dense_retriever.vector_store._collection

    print("\n=== EMBEDDING MODEL VERIFICATION ===")

    print(
        "Query embedding model:",
        website_dense_retriever.embeddings.model
    )

    embedding_sample = website_dense_retriever.vector_store.get(
        limit=1,
        include=["embeddings"]
    )

    print(
        "Stored embedding dimensions:",
        len(embedding_sample["embeddings"][0])
    )

    print(
        "Total indexed chunks:",
        website_dense_retriever.vector_store._collection.count()
    )    

    print("\n=== CHROMA CONFIGURATION ===")
    print("Collection name:", collection.name)
    print("Metadata:", collection.metadata)
    print(
        "Configuration:",
        getattr(collection, "configuration", None)
    )

    print("\n=== CHROMA STORED RECORDS ===")

    metadata_sample = website_dense_retriever.vector_store.get(
        limit=3,
        include=["metadatas"]
    )

    for record_id, metadata in zip(
        metadata_sample["ids"],
        metadata_sample["metadatas"]
    ):
        print("Chroma ID:", record_id)
        print("Metadata:", metadata)

    # Temporary test
    docs = website_dense_retriever.retrieve(
        "What is the role of the NIHR RDN?",
        k=6
    )

    print("\n=== DENSE RETRIEVAL TEST ===")

    for rank, doc in enumerate(docs, start=1):

        print(f"\nRank: {rank}")
        print("Document ID:", getattr(doc, "id", None))
        print("Metadata:", doc.metadata)
        print("Distance:", doc.metadata.get("distance"))
        print("Content:", doc.page_content[:150])
    
    # Sparse retrievers - BM25
    website_chunks = load_website_chunks(
        path=website_chunks_path
    )
    website_sparse_retriever = BM25LangChainRetriever(
        chunks=website_chunks,
        top_k=20,
        remove_stop_words=False
    )

    query = "What is the role of the NIHR RDN?"

    bm25 = website_sparse_retriever.retriever.vectorizer

    print("\n=== BM25 TOKENISATION VERIFICATION ===")

    tokens = website_sparse_retriever._tokenize_query(query)

    print("Query tokens:", tokens)

    for term in ["NIHR", "nihr", "RDN", "rdn", "rdn?"]:
        print(f"{term}: IDF = {bm25.idf.get(term)}")


    from collections import Counter

    print("\n=== BM25 DUPLICATE VERIFICATION ===")

    chunk_ids = [
        doc.metadata["chunk_id"]
        for doc in website_sparse_retriever.documents
    ]

    counts = Counter(chunk_ids)

    duplicates = {
        chunk_id: count
        for chunk_id, count in counts.items()
        if count > 1
    }

    print("Total documents:", len(chunk_ids))
    print("Unique chunk IDs:", len(counts))
    print("IDs with duplicates:", len(duplicates))
    print("Excess entries:", len(chunk_ids) - len(counts))

    for chunk_id, count in list(duplicates.items())[:10]:
        print(f"{count} occurrences: {chunk_id}")

    bm25 = website_sparse_retriever.retriever.vectorizer

    print("\n=== BM25 CONFIGURATION ===")

    print("Algorithm:", type(bm25).__name__)
    print("k1:", bm25.k1)
    print("b:", bm25.b)
    print("Epsilon:", bm25.epsilon)
    print("Corpus size:", bm25.corpus_size)
    print("Average document length:", bm25.avgdl)    

    print("\n=== CORPUS VERIFICATION ===")

    chroma_ids = set(
        website_dense_retriever.vector_store.get(
            include=[]
        )["ids"]
    )

    bm25_ids = {
        doc.metadata["chunk_id"]
        for doc in website_sparse_retriever.documents
    }

    print("Chroma chunks:", len(chroma_ids))
    print("BM25 chunks:", len(bm25_ids))

    print("Common chunks:", len(chroma_ids & bm25_ids))

    print("Chroma-only chunks:", len(chroma_ids - bm25_ids))

    print("BM25-only chunks:", len(bm25_ids - chroma_ids))

    if chroma_ids != bm25_ids:
        raise RuntimeError(
            "Dense and sparse retrieval corpora do not match. "
            "Execution stopped to prevent invalid retrieval results."
        )

    print("\n=== BM25 RETRIEVAL TEST ===")

    sparse_results = website_sparse_retriever.search(
        "What is the role of the NIHR RDN?",
        top_k=6,
        normalize_scores=True
    )

    for rank, result in enumerate(sparse_results, start=1):

        print(f"\nRank: {rank}")
        print("Chunk ID:", result.get("chunk_id"))
        print("Metadata:", result.get("metadata"))
        print("BM25 score:", result.get("bm25_score"))
        print("Normalised score:", result.get("bm25_score_norm"))
        print("Content:", result["document"][:150])



    logger.info("Loading hybrid retriever...")

    website_retriever = HybridRetriever(
        dense_retriever=website_dense_retriever,
        sparse_retriever=website_sparse_retriever,
        dense_weight=0.6,
        sparse_weight=0.4,
        top_k=3,
        candidate_k=20
    )

    print("\n=== HYBRID RETRIEVAL CONFIGURATION ===")

    print("Embedding model:",
        website_dense_retriever.embeddings.model)

    print("Chroma metric:",
        website_dense_retriever.vector_store._collection.metadata)

    print("Dense default k:",
        website_dense_retriever.k)

    print("BM25 default k:",
        website_sparse_retriever.top_k)

    print("Stop-word removal:",
        website_sparse_retriever.remove_stop_words)

    print("Dense weight:",
        website_retriever.dense_weight)

    print("BM25 weight:",
        website_retriever.sparse_weight)

    print("Candidate k:",
        website_retriever.candidate_k)

    print("Final top-k:",
        website_retriever.top_k)

    bm25 = website_sparse_retriever.retriever.vectorizer

    print("BM25 algorithm:", type(bm25).__name__)
    print("BM25 k1:", bm25.k1)
    print("BM25 b:", bm25.b)
    print("BM25 epsilon:", bm25.epsilon)
    print("BM25 corpus size:", bm25.corpus_size)
    print("BM25 average document length:", bm25.avgdl)    

    print("\n=== CORPUS VERIFICATION ===")

    chroma_ids = set(
        website_dense_retriever.vector_store.get(
            include=[]
        )["ids"]
    )

    bm25_ids = {
        doc.metadata["chunk_id"]
        for doc in website_sparse_retriever.documents
    }

    print("Chroma chunks:", len(chroma_ids))
    print("BM25 chunks:", len(bm25_ids))

    print("Common chunks:", len(chroma_ids & bm25_ids))

    print("Chroma-only chunks:", len(chroma_ids - bm25_ids))

    print("BM25-only chunks:", len(bm25_ids - chroma_ids))

    print("Identical chunk ID sets:", chroma_ids == bm25_ids)

    # ==========================================
    # HYBRID RETRIEVAL TEST
    # ==========================================

    query = "What is the role of the NIHR RDN?"

    results = website_retriever.retrieve(query, k=40)

    print("\n=== FINAL HYBRID RETRIEVAL TEST ===")
    print("Total final chunks:", len(results))

    for rank, doc in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print("Chunk ID:", doc.metadata.get("chunk_id"))

        print("Distance:", doc.metadata.get("distance"))

        print("Dense score:", doc.metadata.get("vector_score"))

        print("BM25 score:", doc.metadata.get("bm25_score"))

        print("Final score:", doc.metadata.get("final_score"))

        print("Content:", doc.page_content[:200])

    # ==========================================
    # END OF HYBRID RETRIEVAL TEST
    # ==========================================    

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
        reflection_agent=ReflectionAgent(
            max_context_chars=25000,
            enable_context_optimisation=True
        ),
        answer_agent=AnswerAgent(),
        sql_answer_correction_agent=SQLAnswerCorrectionAgent(),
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
        sql_route = result.get("route") in ("sql_cpms", "sql_bpor")
        publication_allowed = not sql_route or (
            result.get("answer_published") is True
            and result.get("answer_verified") is True
            and result.get("sql_executed") is True
            and result.get("context_grade") == "FULL"
            and result.get("correction_action") == "ACCEPT"
            and isinstance(answer, str)
            and bool(answer.strip())
        )

        if not publication_allowed:
            clarification_allowed = (
                sql_route
                and result.get("correction_action") == "REQUEST_CLARIFICATION"
                and result.get("answer_published") is False
                and result.get("answer_verified") is False
                and result.get("context_grade") in ("PARTIAL", "NONE")
            )

            if clarification_allowed:
                if result.get("route") == "sql_cpms":
                    answer = (
                        "Please clarify the intended business definition "
                        "or specialty assignment scope before I can "
                        "provide a verified answer."
                    )
                else:
                    answer = (
                        "Please clarify the intended business definition "
                        "or requested study population before I can "
                        "provide a verified answer."
                    )

                logger.info("CLI displayed controlled clarification request.")

            else:
                answer = "A fully verified SQL answer is not available."

                logger.warning(
                    "CLI withheld SQL answer: publication requirements not met."
                )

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
        sources = result.get("sources", []) if publication_allowed else []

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