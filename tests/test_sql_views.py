from src.agents.sql_agent import SQLAgent

def main():
    agent = SQLAgent(database_name="CPMS")

    print("\n=== AVAILABLE CPMS VIEWS ===")
    for name in agent.db.get_usable_table_names():
        print(name)

    print("\n=== VIEW SCHEMA ===")
    print(agent.db.get_table_info())

if __name__ == "__main__":
    main()