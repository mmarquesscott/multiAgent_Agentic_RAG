from src.agents.reflection_agent import ReflectionAgent


def main():
    agent = ReflectionAgent()

    question = "Can a man participate in a menopause study?"

    website_context = """
Everyone can take part in research. You can get involved if you are affected
by the health condition being studied.
"""

    dataset_context = """
ISRCTN: ISRCTN21554333
Title: ESTEEM: A clinical trial testing whether testosterone can help improve
the quality of life during menopause
Age group: Adult
Sex: Female
Recruitment status: Recruiting
"""

    grade = agent.grade_context(
        question=question,
        website_context=website_context,
        dataset_context=dataset_context,
    )

    print("GRADE:")
    print(grade)

    rewritten = agent.rewrite_question(question)

    print("\nREWRITTEN QUESTION:")
    print(rewritten)


if __name__ == "__main__":
    main()