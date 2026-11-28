import json
import random
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

def generate_questions(chunk_text: str, question_type: str) -> str:

    instructions = {
        "exact_match": "Ask about a specific acronym, term, or explicit fact.",
        "semantic": "Ask a question requiring paraphrasing or conceptual understanding.",
        "domain_specific": "Ask about specialist NIHR or UK health and care research knowledge.",
        "procedural": "Ask about a procedure, process, or sequence of steps."
    }

    response = llm.invoke([
        SystemMessage(content=f"""
You are generating evaluation questions for a domain-specific NIHR RAG system.

Generate ONE question of type: {question_type}.

Category requirement:
{instructions[question_type]}

Rules:
- The question must be answerable using ONLY the supplied chunk.
- Do not invent information.
- Do not include the answer.
- Do not include numbering.
- If the chunk cannot support this category, return NONE.
"""),
        HumanMessage(content=chunk_text)
    ])

    return response.content.strip()

def classify_question(question: str) -> dict:

    response = llm.invoke([
        SystemMessage(content="""
You are classifying evaluation questions for an NIHR domain-specific RAG system.

Assign one primary question type:

- exact_match
- semantic
- domain_specific
- procedural

Rules:
- exact_match: requires specific terminology or acronym matching.
- semantic: requires conceptual understanding or paraphrasing.
- domain_specific: requires specialist NIHR or UK health and care research knowledge.
- procedural: asks about steps or processes.

Return valid JSON only:
{
    "question_type": "...",
    "reason": "..."
}
"""),
        HumanMessage(content=question)
    ])

    return json.loads(response.content)


if __name__ == "__main__":

    json_path = Path("./data/website_chunks.json")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"] if isinstance(data, dict) else data

    random.seed(42)
    random.shuffle(chunks)

    TARGET_PER_CATEGORY = 15

    categories = [
        "exact_match",
        "semantic",
        "domain_specific",
        "procedural"
    ]

    category_counts = {
        category: 0 for category in categories
    }

    evaluation_dataset = []
    existing_questions = set()
    question_counter = 1

    # Generate questions from individual source chunks
    for category in categories:

        for chunk in chunks:

            if category_counts[category] >= TARGET_PER_CATEGORY:
                break

            chunk_text = (
                chunk.get("document")
                or chunk.get("content")
                or chunk.get("text")
            )

            chunk_id = chunk.get("chunk_id")

            if not chunk_text or not chunk_id:
                continue

            question = generate_questions(
                chunk_text,
                category
            )

            if not question or question.upper() == "NONE":
                continue

            question_key = question.strip().casefold()

            if question_key in existing_questions:
                continue

            # Validate the generated category
            classification = classify_question(question)

            if classification["question_type"] != category:
                continue

            evaluation_dataset.append({
                "question_id": f"Q{question_counter:04d}",
                "question": question,
                "question_type": category,
                "reference": None,  # Fill after independent source verification
                "reference_source": {
                    "source": chunk.get("source"),
                    "chunk_id": chunk_id,
                    "verified": False,
                },
                "classification_reason": classification["reason"],
                "relevant_chunk_ids": [chunk_id],
                "source": [chunk.get("source")],
                "relevance_scores": {
                    chunk_id: 2
                }
            })

            existing_questions.add(question_key)
            category_counts[category] += 1
            question_counter += 1

            print(
                f"{category}: "
                f"{category_counts[category]}/{TARGET_PER_CATEGORY}"
            )

    # Save evaluation dataset (reference answers remain unverified placeholders)
    output_path = Path("./data/evaluation_questions.json")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            evaluation_dataset,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nEvaluation dataset summary:")

    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print(f"\nTotal questions: {len(evaluation_dataset)}")
    print(f"Saved to: {output_path}")
    print("Reference answers are null until independently verified.")
