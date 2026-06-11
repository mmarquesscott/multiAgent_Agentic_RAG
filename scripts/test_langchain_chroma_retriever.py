from src.retrieval.langchain_chroma_retriever import (
    LangChainChromaRetriever,
)


def main():
    retriever = LangChainChromaRetriever(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
        k=5,
    )

    docs = retriever.retrieve(
        "How can I take part in health research?"
    )

    print(f"Retrieved {len(docs)} documents")

    for i, doc in enumerate(docs, start=1):
        print("\n" + "=" * 60)
        print(f"Document {i}")
        print("Metadata:", doc.metadata)
        print("Content:")
        print(doc.page_content[:500])


if __name__ == "__main__":
    main()