from src.agents.answer_agent import AnswerAgent

def main():
    agent = AnswerAgent()

    question = "Can a man participate in a menopause study?"

    website_context = """
Everyone can take part in research, but eligibility depends on the study.
"""

    dataset_context = """
ISRCTN: ISRCTN21554333
Title: ESTEEM: A clinical trial testing whether testosterone can help improve quality of life during menopause
Sex: Female
Recruitment status: Recruiting
"""

    result = agent.generate_with_reflection(
        question=question,
        website_context=website_context,
        dataset_context=dataset_context,
        context_grade="PARTIAL",
    )

    print("DRAFT ANSWER:")
    print(result["draft_answer"])

    print("\nCRITIQUE:")
    print(result["critique"])

    print("\nFINAL ANSWER:")
    print(result["answer"])


if __name__ == "__main__":
    main()