"""Paired C2-C4 answer generation using frozen E0 rankings."""

import argparse
import importlib.metadata as md
import os
import sys
import json

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from scripts.run_answer_evaluation_e4 import (
    load,
    digest,
    filehash,
    save
)

ROOT = Path(__file__).resolve().parents[1]

E0 = ROOT / "data/experiments/E0_chunking/configurations"

OUT = ROOT / "data/experiments/E0_end_to_end"

CONFIGURATIONS = {
    "E0-C2": 4427,
    "E0-C4": 2321
}

QUESTION_FILE = E0 / "evaluation_questions.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare():

    completion = load(
        E0 / "retrieval_completion.json"
    )

    require(
        completion["all_validations_passed"],
        "E0 retrieval validation failed"
    )

    require(
        completion["total_question_configuration_pairs"]
        == 295,
        "Unexpected retrieval coverage"
    )

    require(
        filehash(E0 / "retrieval_manifest.json")
        == completion["retrieval_manifest_sha256"],
        "Retrieval manifest hash mismatch"
    )

    generation = load(
        E0 / "generation_completion.json"
    )

    require(
        filehash(QUESTION_FILE)
        == generation["frozen_questions_sha256"],
        "Frozen questions changed"
    )

    questions = load(QUESTION_FILE)

    require(
        len(questions) == 59,
        "Expected 59 questions"
    )

    require(
        len({q["question_id"] for q in questions}) == 59,
        "Duplicate question IDs"
    )

    summaries = {
        r["configuration"]: r
        for r in completion["configurations"]
    }

    configuration_rows = {}

    hashes = {
        str(QUESTION_FILE.relative_to(ROOT)):
            filehash(QUESTION_FILE),
        str(
            (E0 / "retrieval_manifest.json").relative_to(ROOT)
        ): filehash(E0 / "retrieval_manifest.json")
    }

    for config, expected_count in CONFIGURATIONS.items():

        folder = E0 / config

        rankings_path = folder / "retrieval_results.json"
        corpus_path = folder / "website_chunks.json"
        stats_path = folder / "corpus_statistics.json"

        require(
            filehash(rankings_path)
            == summaries[config]["results_sha256"],
            f"Ranking hash mismatch: {config}"
        )

        stats = load(stats_path)

        require(
            filehash(corpus_path) == stats["corpus_sha256"],
            f"Corpus hash mismatch: {config}"
        )

        corpus = {
            r["chunk_id"]: r["content"]
            for r in load(corpus_path)
        }

        require(
            len(corpus) == expected_count,
            f"Unexpected corpus size: {config}"
        )

        records = load(rankings_path)

        rankings = {
            r["question_id"]: r
            for r in records
        }

        require(
            len(records) == len(rankings) == 59,
            f"Invalid ranking count: {config}"
        )

        require(
            set(rankings)
            == {q["question_id"] for q in questions},
            f"Question IDs mismatch: {config}"
        )

        configuration_rows[config] = rankings

        for path in (rankings_path, corpus_path, stats_path):

            hashes[str(path.relative_to(ROOT))] = (
                filehash(path)
            )

        for q in questions:

            qid = q["question_id"]
            r = rankings[qid]

            require(
                r["question"] == q["question"],
                f"Question mismatch: {config} {qid}"
            )

            top = r["top_candidates"]

            require(
                len(top) == 3,
                f"Invalid top-k: {config} {qid}"
            )

            require(
                [c["rank"] for c in top] == [1, 2, 3],
                f"Invalid ranks: {config} {qid}"
            )

            require(
                len({c["chunk_id"] for c in top}) == 3,
                f"Duplicate retrieved chunks: {config} {qid}"
            )

            for candidate in top:

                cid = candidate["chunk_id"]

                require(
                    cid in corpus,
                    f"Missing chunk: {cid}"
                )

                require(
                    candidate["content"] == corpus[cid],
                    f"Content mismatch: {cid}"
                )

                require(
                    bool(candidate["content"].strip()),
                    f"Empty chunk: {cid}"
                )

    rows = []

    for q in questions:

        qid = q["question_id"]

        reference = q["reference"]
        source = q["reference_source"]

        require(
            isinstance(reference, str)
            and bool(reference.strip()),
            f"Missing reference: {qid}"
        )

        require(
            source.get("verified") is True,
            f"Unverified reference: {qid}"
        )

        for config in CONFIGURATIONS:

            r = configuration_rows[config][qid]
            top = r["top_candidates"]

            rows.append({
                "dataset": "e0",
                "question_id": qid,
                "configuration": config,
                "question": q["question"],
                "question_type": q.get("question_type"),
                "retrieval_query": q["question"],
                "query_changed": False,
                "retrieved_chunk_ids": [
                    c["chunk_id"] for c in top
                ],
                "retrieved_contexts": [
                    c["content"] for c in top
                ],
                "retrieved_context_tokens":
                    r["retrieved_context_tokens"],
                "retrieval_seconds":
                    r["retrieval_seconds"],
                "reference": reference.strip(),
                "reference_source": source,
                "reference_review_required": qid == "Q0027"
            })

    require(
        len(rows) == 118,
        "Expected 118 paired records"
    )

    return rows, hashes


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    parser.add_argument(
        "--question-id"
    )

    args = parser.parse_args()

    rows, hashes = prepare()

    require(
        md.version("ragas") == "0.4.3",
        "Expected RAGAS 0.4.3"
    )

    if args.pilot:

        pilot_ids = list(dict.fromkeys(
            r["question_id"] for r in rows
        ))[:3]

        rows = [
            r for r in rows
            if r["question_id"] in pilot_ids
        ]

    if args.question_id:

        rows = [
            r for r in rows
            if r["question_id"] == args.question_id
        ]

    require(bool(rows), "No selected questions")

    print("\n=== E0 ANSWER EVALUATION ===")
    print("Configurations:", list(CONFIGURATIONS))
    print("Selected records:", len(rows))
    print("Input validation: PASSED")

    if args.dry_run:
        print("Dry run complete. No API calls.")
        return 0

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    require(
        bool(os.getenv("OPENAI_API_KEY")),
        "OPENAI_API_KEY missing"
    )

    from src.agents.answer_agent import AnswerAgent
    from src.agents.reflection_agent import ReflectionAgent
    from src.agents.website_rag_agent import WebsiteRAGAgent

    reflection = ReflectionAgent(
        model="gpt-4o-mini",
        max_context_chars=20000,
        enable_context_optimisation=False
    )

    answer = AnswerAgent(
        model="gpt-4o-mini"
    )

    formatter = WebsiteRAGAgent(
        retriever=None
    )

    agent_files = [
        ROOT / "src/agents/answer_agent.py",
        ROOT / "src/agents/reflection_agent.py",
        ROOT / "src/agents/website_rag_agent.py"
    ]

    manifest = {
        "experiment": "E0_C2_C4_answer_quality",
        "validated_hashes": hashes,
        "script_hash": filehash(Path(__file__)),
        "helper_hash": filehash(
            ROOT / "scripts/run_answer_evaluation_e4.py"
        ),
        "agent_hashes": {
            str(p.relative_to(ROOT)): filehash(p)
            for p in agent_files
        },
        "python": sys.version,
        "packages": {
            p: md.version(p)
            for p in (
                "ragas",
                "langchain-openai",
                "langchain-core",
                "openai",
                "pydantic"
            )
        },
        "model": "gpt-4o-mini",
        "max_context_chars": 20000,
        "context_optimisation": False,
        "semantic_normalisation": False,
        "retrieval": "frozen_E0_top3",
        "reference_review_required": ["Q0027"],
        "none_policy": "AnswerAgent.generate with NONE",
        "reuse": "identical question and ordered context"
    }

    manifest_path = (
        OUT / "configuration/answer_generation_manifest.json"
    )

    if manifest_path.exists():

        require(
            load(manifest_path) == manifest,
            "Generation configuration changed"
        )

    save(manifest_path, manifest)

    cache_path = OUT / "answer_input_cache.json"

    cache = (
        load(cache_path)
        if cache_path.exists() else {}
    )

    failed = 0

    for index, r in enumerate(rows, start=1):

        qid = r["question_id"]
        config = r["configuration"]

        key = digest([
            manifest,
            qid,
            r["question"],
            r["retrieved_contexts"]
        ])

        path = OUT / config / "answers.json"

        records = (
            load(path) if path.exists() else []
        )

        existing = [
            x for x in records
            if x["question_id"] == qid
        ]

        if existing:

            require(
                len(existing) == 1
                and existing[0]["input_hash"] == key,
                f"Checkpoint mismatch: {config} {qid}"
            )

            print(
                f"{index}/{len(rows)} "
                f"{config} {qid}: already complete"
            )

            continue

        try:

            context = formatter.format_docs([
                SimpleNamespace(page_content=c)
                for c in r["retrieved_contexts"]
            ])

            require(
                len(context) <= 20000,
                "Context exceeds reflection limit"
            )

            reused = (
                key in cache
                and "generated_answer" in cache[key]
            )

            if key not in cache:

                start = perf_counter()

                grade = reflection.grade_context(
                    question=r["question"],
                    website_context=context
                )

                validation = (
                    reflection.last_validation_result
                )

                require(
                    grade in ("FULL", "PARTIAL", "NONE")
                    and not validation.get("failure_reason"),
                    f"Reflection failed: {validation}"
                )

                cache[key] = {
                    "context_grade": grade,
                    "reflection_validation": validation,
                    "reflection_seconds":
                        perf_counter() - start,
                    "origin_configuration": config
                }

                save(cache_path, cache)

            item = cache[key]

            if "generated_answer" not in item:

                start = perf_counter()

                response = answer.generate(
                    question=r["question"],
                    website_context=context,
                    context_grade=item["context_grade"]
                )

                require(
                    isinstance(response, str)
                    and bool(response.strip()),
                    "Empty generated answer"
                )

                item.update(
                    generated_answer=response,
                    answer_seconds=perf_counter() - start
                )

                save(cache_path, cache)

            record = dict(
                r,
                **item,
                input_hash=key,
                website_context=context,
                processed_question=r["question"],
                reused_identical_input=reused
            )

            record["generation_seconds"] = (
                item["reflection_seconds"]
                + item["answer_seconds"]
            )

            save(path, records + [record])

            print(
                f"{index}/{len(rows)} "
                f"{config} {qid}: "
                f"{item['context_grade']}; "
                f"{record['generation_seconds']:.2f}s; "
                f"reused={reused}",
                flush=True
            )

        except Exception as exc:

            failed += 1

            with (OUT / "answer_failures.jsonl").open(
                "a", encoding="utf-8"
            ) as file:

                file.write(json.dumps({
                    "question_id": qid,
                    "configuration": config,
                    "error": str(exc)
                }) + "\n")

            print(
                f"FAILED {config} {qid}: {exc}",
                file=sys.stderr
            )

    print("\n=== GENERATION SUMMARY ===")
    print("Selected records:", len(rows))
    print("Failures:", failed)

    for config in CONFIGURATIONS:

        path = OUT / config / "answers.json"

        records = load(path) if path.exists() else []

        print(f"{config}: {len(records)}/59 saved")

    print("Output:", OUT)

    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())