from src.agents.website_rag_agent import WebsiteRAGAgent
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever


def main():
    retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
        k=3,
    )

    agent = WebsiteRAGAgent(
        retriever=retriever,
    )

    question = "How can I take part in research?"

    docs = agent.retrieve(question)

    print(f"Retrieved {len(docs)} website documents")

    print("\nFORMATTED CONTEXT:")
    context = agent.format_docs(docs)
    print(context[:1500])

    print("\nSOURCES:")
    for doc in docs:
        print(doc.metadata)


if __name__ == "__main__":
    main()