"""Six-metric RAGAS evaluation for the multi-agent RAG project.

Run from project root:
  python -m scripts.run_ragas_evaluation_updated --question-id Q0001 --strict
  python -m scripts.run_ragas_evaluation_updated --limit 5
  python -m scripts.run_ragas_evaluation_updated

Requires ragas 0.4.x and the dependencies of run_ragas_evaluation_improved.py.
Only independently verified reference answers are used for reference-based metrics.
"""

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerCorrectness,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
    SemanticSimilarity,
)

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "rag_answer_evaluation.json"
OUTPUT_DIR = BASE_DIR / "data" / "ragas_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSON = OUTPUT_DIR / "ragas_six_metrics.json"
RESULTS_CSV = OUTPUT_DIR / "ragas_six_metrics.csv"
SUMMARY_CSV = OUTPUT_DIR / "ragas_six_metrics_summary.csv"
DIAGNOSTICS_CSV = OUTPUT_DIR / "ragas_six_metrics_relevancy_diagnostics.csv"

METRIC_NAMES = [
    "faithfulness", "answer_relevancy", "context_recall", "context_precision",
    "answer_correctness", "answer_similarity",
]
QUESTION_TYPES = {"exact_match", "semantic", "domain_specific", "procedural"}
load_dotenv(BASE_DIR / ".env")


def safe_score(value):
    try:
        score = float(value)
        return score if math.isfinite(score) else None
    except (TypeError, ValueError):
        return None


def load_records():
    with INPUT_FILE.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {INPUT_FILE}")
    return records


def verified_reference(record):
    reference = record.get("reference")
    source = record.get("reference_source")
    if (isinstance(reference, str) and reference.strip()
            and isinstance(source, dict) and source.get("verified") is True):
        return reference.strip()
    return None


def prepare(records):
    prepared = []
    for record in records:
        qid = record.get("question_id", "unknown")
        question = record.get("question")
        answer = record.get("generated_answer")
        contexts = record.get("retrieved_contexts")
        if not isinstance(question, str) or not question.strip():
            print(f"Skipping {qid}: missing question")
            continue
        if not isinstance(answer, str) or not answer.strip():
            print(f"Skipping {qid}: missing generated answer")
            continue
        if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            print(f"Skipping {qid}: retrieved_contexts must be a list of strings")
            continue
        contexts = [c.strip() for c in contexts if c.strip()]
        if not contexts:
            print(f"Skipping {qid}: no retrieved contexts")
            continue
        prepared.append((record, question.strip(), answer.strip(), contexts, verified_reference(record)))
    return prepared


class DebugResponseRelevancy(ResponseRelevancy):
    """Retain the diagnostic output of the user's original improved script."""

    def _calculate_score(self, answers, row):
        generated_questions = [answer.question for answer in answers]
        noncommittal_flags = [bool(answer.noncommittal) for answer in answers]
        score = super()._calculate_score(answers, row)
        if generated_questions and all(generated_questions):
            similarities = self.calculate_similarity(row["user_input"], generated_questions)
            semantic_similarity = float(similarities.mean())
        else:
            semantic_similarity = None
        print("\nANSWER RELEVANCY DIAGNOSTICS")
        print("Original question:", row["user_input"])
        print("Generated questions:", generated_questions)
        print("Noncommittal flags:", noncommittal_flags)
        print("Semantic similarity:", semantic_similarity)
        print("Official RAGAS score:", score)
        return score


def run_group(items, metrics, strict, batch_size):
    if not items:
        return []
    samples = []
    for record, question, answer, contexts, reference in items:
        kwargs = dict(user_input=question, response=answer, retrieved_contexts=contexts)
        if reference is not None:
            kwargs["reference"] = reference
        samples.append(SingleTurnSample(**kwargs))
    result = evaluate(
        dataset=EvaluationDataset(samples=samples),
        metrics=metrics,
        raise_exceptions=strict,
        show_progress=True,
        batch_size=batch_size,
    )
    print("\nRAW RAGAS SCORES")
    for score in result.scores:
        print(score)
    if len(result.scores) != len(items):
        raise RuntimeError("RAGAS returned an unexpected number of score rows")
    return result.scores


def calculate_summary(df):
    rows = []
    groups = [("all", df)] + [
        (str(name), group) for name, group in df.groupby("question_type", dropna=False)
    ]
    for name, subset in groups:
        row = {"group": name, "questions": len(subset),
               "verified_references": int(subset["reference_verified"].sum())}
        for metric in METRIC_NAMES:
            values = pd.to_numeric(subset[metric], errors="coerce")
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_median"] = values.median()
            row[f"{metric}_valid_count"] = int(values.notna().sum())
            row[f"{metric}_missing_count"] = int(values.isna().sum())
            row[f"{metric}_zero_count"] = int(values.eq(0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id", help="Evaluate a single question, e.g. Q0001")
    parser.add_argument("--limit", type=int, help="Maximum number of selected questions")
    parser.add_argument("--strict", action="store_true", help="Raise errors rather than return missing metric scores")
    parser.add_argument("--relevancy-strictness", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=3)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.relevancy_strictness < 1 or args.batch_size < 1:
        parser.error("--relevancy-strictness and --batch-size must be positive")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")

    records = [r for r in load_records() if r.get("question_type") in QUESTION_TYPES]
    if args.question_id:
        records = [r for r in records if r.get("question_id") == args.question_id]
        if not records:
            raise ValueError(f"Question {args.question_id} not found in eligible records")
    if args.limit is not None:
        records = records[:args.limit]
    prepared = prepare(records)
    if not prepared:
        raise RuntimeError("No valid evaluation records with answers and contexts")

    verified_items = [item for item in prepared if item[4] is not None]
    unverified_items = [item for item in prepared if item[4] is None]
    print("\nRAGAS SIX-METRIC EVALUATION")
    print("=" * 50)
    print(f"Selected: {len(records)}; usable: {len(prepared)}")
    print(f"Verified references: {len(verified_items)}; without verified references: {len(unverified_items)}")

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    def base_metrics():
        return [
            Faithfulness(llm=llm),
            DebugResponseRelevancy(llm=llm, embeddings=embeddings,
                                   strictness=args.relevancy_strictness),
        ]

    score_by_id = {}
    if verified_items:
        print("\nEvaluating verified references (six metrics)...")
        metrics = base_metrics() + [
            LLMContextRecall(llm=llm),
            LLMContextPrecisionWithReference(llm=llm),
            AnswerCorrectness(llm=llm, embeddings=embeddings),
            SemanticSimilarity(embeddings=embeddings),
        ]
        for item, scores in zip(verified_items, run_group(verified_items, metrics, args.strict, args.batch_size)):
            score_by_id[item[0]["question_id"]] = scores

    if unverified_items:
        print("\nEvaluating records without verified references (two metrics)...")
        for item, scores in zip(unverified_items, run_group(unverified_items, base_metrics(), args.strict, args.batch_size)):
            score_by_id[item[0]["question_id"]] = scores

    outputs = []
    for record, question, answer, contexts, reference in prepared:
        qid = record["question_id"]
        scores = score_by_id[qid]
        output = {
            "question_id": qid,
            "question_type": record.get("question_type"),
            "question": question,
            "generated_answer": answer,
            "reference": reference,
            "reference_verified": reference is not None,
            "retrieved_context_count": len(contexts),
        }
        # RAGAS metric names vary across versions; map canonical names explicitly.
        aliases = {
            "faithfulness": ("faithfulness",),
            "answer_relevancy": ("answer_relevancy", "response_relevancy"),
            "context_recall": ("context_recall", "llm_context_recall"),
            "context_precision": (
                "llm_context_precision_with_reference",
                "context_precision",
            ),
            "answer_correctness": ("answer_correctness",),
            "answer_similarity": ("answer_similarity", "semantic_similarity"),
        }
        for metric, keys in aliases.items():
            value = next((scores[k] for k in keys if k in scores), None)
            output[metric] = safe_score(value)
        outputs.append(output)

    with RESULTS_JSON.open("w", encoding="utf-8") as file:
        json.dump(outputs, file, indent=2, ensure_ascii=False)
    df = pd.DataFrame(outputs)
    df.to_csv(RESULTS_CSV, index=False)
    summary = calculate_summary(df)
    summary.to_csv(SUMMARY_CSV, index=False)
    diagnostics = df[df["answer_relevancy"].isna() | df["answer_relevancy"].eq(0)].copy()
    diagnostics["status"] = diagnostics["answer_relevancy"].apply(
        lambda score: "missing_or_failed" if pd.isna(score) else "zero_check_noncommittal"
    )
    diagnostics.to_csv(DIAGNOSTICS_CSV, index=False)
    print("\nEVALUATION SUMMARY")
    print(summary.to_string(index=False))
    print("\nResults saved:")
    for path in (RESULTS_JSON, RESULTS_CSV, SUMMARY_CSV, DIAGNOSTICS_CSV):
        print(path)
    missing = {metric: int(df[metric].isna().sum()) for metric in METRIC_NAMES}
    print("Missing scores by metric:", missing)
    if any(missing.values()):
        print("NOTE: Missing reference-dependent metrics are expected for unverified references; other missing values require review.")


if __name__ == "__main__":
    main()
