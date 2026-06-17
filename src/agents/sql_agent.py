import pandas as pd
from sqlalchemy import create_engine

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_openai import ChatOpenAI


class SQLAgent:
    """Agent for structured questions over a CSV file."""

    def __init__(
        self,
        csv_path: str = "./data/ISRCTN_studies.csv",
        db_path: str = "./data/studies.db",
        table_name: str = "studies",
        model: str = "gpt-4o-mini",
    ):
        self.csv_path = csv_path
        self.db_path = db_path
        self.table_name = table_name

        self._load_csv_to_sqlite()

        self.db = SQLDatabase.from_uri(
            f"sqlite:///{self.db_path}"
        )

        self.llm = ChatOpenAI(
            model=model,
            temperature=0,
        )

        self.toolkit = SQLDatabaseToolkit(
            db=self.db,
            llm=self.llm,
        )

        self.agent = create_sql_agent(
            llm=self.llm,
            toolkit=self.toolkit,
            verbose=True,
            agent_type="openai-tools",
        )

    def _load_csv_to_sqlite(self):
        df = pd.read_csv(
            self.csv_path,
            low_memory=False,
        )

        engine = create_engine(
            f"sqlite:///{self.db_path}"
        )

        df.to_sql(
            self.table_name,
            engine,
            if_exists="replace",
            index=False,
        )

    def answer(self, question: str) -> dict:
        result = self.agent.invoke(
            {"input": question}
        )

        return {
            "answer": result["output"],
            "source": "sql_database",
        }