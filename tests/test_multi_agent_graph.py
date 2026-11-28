from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.agents.sql_agent import SQLAgent
from src.agents.website_rag_agent import WebsiteRAGAgent
from src.agents.reflection_agent import ReflectionAgent
from src.agents.answer_agent import AnswerAgent
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever


def main():
    website_retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
        k=3,                
    )

    dataset_retriever = LangChainChromaRetriever(
        collection_name="dataset_rag",
        persist_directory="./data/chroma_db",
        k=3,
    )

    agent = MultiAgentRAGGraph(
        sql_agent=SQLAgent(
            csv_path="./data/ISRCTN_studies.csv",
            db_path="./data/studies.db",
            table_name="BPoRDataset",
        ),
        website_agent=WebsiteRAGAgent(website_retriever),
        reflection_agent=ReflectionAgent(),
        answer_agent=AnswerAgent(),
    )

    questions = [
#        "What is the process for setting a study?"
#        "What is the title of study ISRCTN22576507?",
#        "Who funded the study ISRCTN22576507?",
#        "How many studies are recruiting?",
#        "Can a man participate in a menopause study?",
#        "What diabetes studies are recruiting?",
#        "What is the process for setting a study?",
#        "what are the different parts of the research system collect, store and use research delivery data?",
#        "What is the purpose of the RDDI Project?"
        "what are the title and recruiting date of study related to menthal health in women?"
    ]

    for question in questions:
        result = agent.answer(question)

        print("\nQUESTION:")
        print(question)

        print("\nROUTE:")
        print(result["route"])

        print("\nGRADE:")
        print(result["context_grade"])

        print("\nANSWER:")
        print(result["answer"])


if __name__ == "__main__":
    main()