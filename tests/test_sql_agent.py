from src.agents.sql_agent import SQLAgent

agent = SQLAgent(database_name="CPMS")

questions = [
    "How many studies are in CPMS?",
    "How many distinct studies have recorded research activity?",
    "How many research site records are in CPMS?",
]

for question in questions:
    print("\nQuestion:", question)

    result = agent.answer(question)

    print("Answer:", result["answer"])