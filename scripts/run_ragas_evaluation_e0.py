"""Score paired E0 C2-C4 answers using the final E4 methodology."""

from pathlib import Path

from scripts.run_answer_evaluation_e0 import (
    ROOT,
    OUT,
    CONFIGURATIONS,
    prepare,
    require,
    load,
    digest,
    filehash
)

from scripts import run_ragas_evaluation_e4_final as scorer


def collect(root, pilot=False):

    expected, hashes = prepare()

    manifest = load(
        OUT / "configuration/answer_generation_manifest.json"
    )

    require(
        manifest["validated_hashes"] == hashes,
        "Generation manifest mismatch"
    )

    require(
        manifest["script_hash"] == filehash(
            ROOT / "scripts/run_answer_evaluation_e0.py"
        ),
        "Answer generation script changed"
    )

    require(
        manifest["helper_hash"] == filehash(
            ROOT / "scripts/run_answer_evaluation_e4.py"
        ),
        "Answer generation helper changed"
    )

    for path, expected_hash in manifest["agent_hashes"].items():

        require(
            filehash(ROOT / path) == expected_hash,
            f"Agent implementation changed: {path}"
        )

    if pilot:

        pilot_ids = list(dict.fromkeys(
            r["question_id"] for r in expected
        ))[:3]

        expected = [
            r for r in expected
            if r["question_id"] in pilot_ids
        ]

    records = {}

    for config in CONFIGURATIONS:

        path = OUT / config / "answers.json"

        for r in load(path):

            key = (
                r["configuration"],
                r["question_id"]
            )

            require(
                r["configuration"] == config,
                f"Configuration mismatch: {key}"
            )

            require(
                key not in records,
                f"Duplicate answer: {key}"
            )

            records[key] = r

    selected = []

    for e in expected:

        key = (
            e["configuration"],
            e["question_id"]
        )

        require(
            key in records,
            f"Missing answer: {key}"
        )

        r = records[key]

        require(
            all(
                r.get(field) == value
                for field, value in e.items()
            ),
            f"Frozen input mismatch: {key}"
        )

        expected_hash = digest([
            manifest,
            e["question_id"],
            e["question"],
            e["retrieved_contexts"]
        ])

        require(
            r["input_hash"] == expected_hash,
            f"Input hash mismatch: {key}"
        )

        require(
            r["context_grade"] in (
                "FULL", "PARTIAL", "NONE"
            ),
            f"Invalid context grade: {key}"
        )

        require(
            not r["reflection_validation"].get(
                "failure_reason"
            ),
            f"Reflection failure: {key}"
        )

        require(
            isinstance(r["generated_answer"], str)
            and bool(r["generated_answer"].strip()),
            f"Empty answer: {key}"
        )

        require(
            r["processed_question"] == e["question"],
            f"Processed question mismatch: {key}"
        )

        selected.append(r)

    require(
        len(selected) == (6 if pilot else 118),
        "Unexpected number of selected records"
    )

    print("E0 answer validation: PASSED")

    return selected


def main():

    # Override the input collector and output location
    # in memory only. Original E4 files remain unchanged.

    scorer.ROOT = ROOT

    scorer.OUT = str(
        OUT.relative_to(ROOT)
    )

    scorer.collect = collect

    return scorer.main()


if __name__ == "__main__":

    raise SystemExit(main())