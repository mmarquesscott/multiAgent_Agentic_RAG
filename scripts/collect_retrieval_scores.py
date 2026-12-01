import json
from pathlib import Path
from scripts.ask_question_multi_agent import load_website_chunks
from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
import hashlib

INPUT_FILE = Path("./data/evaluation_questions.json")
OUTPUT_FILE = Path("./data/retrieval_candidates.json")


def merge_duplicate_candidates(candidates):
    merged = {}

    for candidate in candidates:
        chunk_id = candidate["chunk_id"]

        if chunk_id not in merged:
            merged[chunk_id] = candidate.copy()
        else:
            existing = merged[chunk_id]

            existing["vector_score"] = max(
                existing.get("vector_score", 0.0),
                candidate.get("vector_score", 0.0)
            )

            existing["bm25_score"] = max(
                existing.get("bm25_score", 0.0),
                candidate.get("bm25_score", 0.0)
            )

    return list(merged.values())

def check_labelled_chunks(evaluation_questions, website_chunks):
    corpus_ids = {
        chunk.chunk_id
        for chunk in website_chunks
    }

    missing = []

    for item in evaluation_questions:
        for chunk_id in item.get("relevant_chunk_ids", []):
            if chunk_id not in corpus_ids:
                missing.append({
                    "question_id": item["question_id"],
                    "chunk_id": chunk_id
                })

    print(f"Labelled chunks missing from corpus: {len(missing)}")

    for item in missing[:10]:
        print(item["question_id"], item["chunk_id"])

    return missing

def collect_retrieval_scores(
    retriever,
    evaluation_questions,
    chunk_lookup
):
    results = []

    for index, item in enumerate(
        evaluation_questions, start=1
    ):
        question_id = item["question_id"]
        question = item["question"]

        print(
            f"[{index}/{len(evaluation_questions)}] "
            f"Processing {question_id}"
        )

        # Retrieve candidates from dense and BM25
        candidates = retriever.retrieve_candidates(question)

        if index == 1:
            print("\n=== DENSE SCORE VERIFICATION ===")

            for candidate in candidates:
                distance = candidate.get(
                    "metadata", {}
                ).get("distance")

                if distance is not None:
                    print(
                        "Distance:", distance,
                        "| Dense score:",
                        candidate["vector_score"],
                        "| BM25 score:",
                        candidate["bm25_score"]
                    )

            print("Total unique candidates:", len(candidates))

        # Validate persistent chunk identifiers
        for candidate in candidates:
            chunk_id = candidate.get("chunk_id")

            if not chunk_id or chunk_id.startswith(
                ("dense::", "sparse::")
            ):
                raise ValueError(
                    f"{question_id}: Invalid chunk ID: {chunk_id}"
                )

        # Validate that candidates are unique
        candidate_ids = [
            candidate["chunk_id"]
            for candidate in candidates
        ]

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(
                f"{question_id}: Duplicate candidate IDs"
            )

        labelled_ids = set(item.get("relevance_scores", {}))

        retrieved_ids = {
            candidate["chunk_id"]
            for candidate in candidates
        }

        matched_ids = labelled_ids & retrieved_ids

        print(f"Labelled chunks: {len(labelled_ids)}")
        print(f"Matched labelled chunks: {len(matched_ids)}")
        print(f"Unmatched labelled chunks: {labelled_ids - retrieved_ids}")

        # Load provisional or manually validated labels
        relevance_scores = item.get(
            "relevance_scores", {}
        )

        if not isinstance(relevance_scores, dict):
            raise ValueError(
                f"{question_id}: relevance_scores "
                "must be a JSON object"
            )

        formatted_candidates = []

        for candidate in candidates:
            chunk_id = candidate["chunk_id"]

            formatted_candidates.append({
                "chunk_id": chunk_id,
                "distance": candidate.get("metadata", {}).get("distance"),
                "vector_score": candidate.get("vector_score", 0.0),
                "bm25_score": candidate.get("bm25_score", 0.0),

                # Retrieval membership
                "retrieved_by_dense": candidate["retrieved_by_dense"],
                "retrieved_by_bm25": candidate["retrieved_by_bm25"],

                "relevance": relevance_scores.get(chunk_id)
            })

        results.append({
            "question_id": question_id,
            "candidates": formatted_candidates
        })

        relevant_ids = set(
            item.get("relevant_chunk_ids", [])
        )

        retrieved_ids = {
            candidate["chunk_id"]
            for candidate in formatted_candidates
        }

        found = relevant_ids & retrieved_ids

        print(
            f"  Relevant chunks found: "
            f"{len(found)}/{len(relevant_ids)}"
        )

    return results


def resolve_dense_ids(candidates, chunk_lookup):
    for candidate in candidates:
        chunk_id = candidate["chunk_id"]

        if not chunk_id.startswith("dense::"):
            continue

        source = candidate.get(
            "metadata", {}
        ).get("source", "")

        content = " ".join(
            candidate["document"].split()
        )

        key = (
            source,
            hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()
        )

        persistent_id = chunk_lookup.get(key)

        if persistent_id:
            candidate["chunk_id"] = persistent_id

    return candidates


def build_chunk_lookup(website_chunks):
    lookup = {}

    for chunk in website_chunks:
        source = chunk.source
        content = " ".join(chunk.content.split())

        key = (
            source,
            hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()
        )

        lookup[key] = chunk.chunk_id

    return lookup


def main(retriever, website_chunks):
    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        evaluation_questions = json.load(file)

    if isinstance(evaluation_questions, dict):
        evaluation_questions = (
            evaluation_questions["questions"]
        )

    check_labelled_chunks(
        evaluation_questions,
        website_chunks
    )
    chunk_lookup = build_chunk_lookup(website_chunks)

    results = collect_retrieval_scores(
        retriever,
        evaluation_questions,
        chunk_lookup
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"Saved {len(results)} questions")
    print(f"Output: {OUTPUT_FILE}")




if __name__ == "__main__":

    website_chunks = load_website_chunks()
    target_id = (
        "https://www.hra.nhs.uk/approvals-amendments/"
        "amending-approval_h_add8078cc479d334"
    )

    matching_chunks = [
        chunk
        for chunk in website_chunks
        if chunk.chunk_id == target_id
    ]

    print("Labelled chunk exists:", bool(matching_chunks))

    if matching_chunks:
        print("Labelled chunk content:")
        print(matching_chunks[0].content)


    print("Number of website chunks:", len(website_chunks))
    print("First chunk:", website_chunks[0])

    dense_retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
        embedding_model="text-embedding-3-small",
        k=20,
        search_type="similarity"
    )

    sparse_retriever = BM25LangChainRetriever(
        chunks=website_chunks,
        top_k=20,
        remove_stop_words=False
    )

    retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        dense_weight=0.6,
        sparse_weight=0.4,
        candidate_k=20,
        top_k=3
    )

    main(retriever, website_chunks)