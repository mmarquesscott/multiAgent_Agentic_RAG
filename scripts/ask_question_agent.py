from src.retrieval.multi_collection_retriever import (
    MultiCollectionRetriever,
)


def main():

    print("Loading Agentic RAG chatbot...")

    retriever = MultiCollectionRetriever(
        persist_directory="./data/chroma_db",
        k=3,
    )

    print("Type 'quit' to exit.")

    while True:
        question = input("\nAsk a question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        result = retriever.answer_question(question)

        print("\nANSWER")
        print(result["answer"])

        print("\nWEBSITE SOURCES")
        for doc in result["website_sources"]:
            print(doc.metadata)
            print(doc.page_content[:300])
            print("-" * 60)

        print("\nDATASET SOURCES")
        for doc in result["dataset_sources"]:
            print(doc.metadata)
            print(doc.page_content[:300])
            print("-" * 60)


if __name__ == "__main__":
    main()