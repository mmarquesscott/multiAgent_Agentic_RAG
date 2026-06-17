from src.agents.sql_agent import SQLAgent


def main():
    agent = SQLAgent(
        csv_path="./data/ISRCTN_studies.csv",
        db_path="./data/studies.db",
        table_name="studies",
    )

    questions = [
        "How many studies are recruiting?",
        "Who funded the study ISRCTN22576507?",
        "What is the title of study ISRCTN22576507?",
        "How many studies are funded by NIHR?",
    ]

    for question in questions:
        print("\nQUESTION:")
        print(question)

        result = agent.answer(question)

        print("\nANSWER:")
        print(result["answer"])


if __name__ == "__main__":
    main()