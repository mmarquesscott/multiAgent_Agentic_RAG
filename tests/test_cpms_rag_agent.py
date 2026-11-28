
from src.agents.sql_agent import SQLAgent

print("\n=== TESTING CPMS RAG SQL AGENT ===")

agent = SQLAgent(
    database_name="CPMS_RAG",
    model="gpt-4o-mini",
)

print("\nAvailable tables:")
print(agent.db.get_usable_table_names())

print("\n=== DATABASE SCHEMA ===")
print(agent.db.get_table_info())

question = "How many distinct studies are recorded in CPMS?"

print("\nQuestion:", question)

result = agent.answer(question)

print("\nAnswer:", result["answer"])
print("SQL executed:", result["sql_executed"])
