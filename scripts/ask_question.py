from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.chatbot_retriever import ChatbotRetriever
from src.vectorstore.chroma_vector_store import ChromaVectorStore

def main():
    print("Loading RAG chatbot...")

    embedding_generator = EmbeddingGenerator()

    source = input(
        "Retrieve from website or dataset? "
    ).strip().lower()

    if source == "dataset":
        collection_name = "dataset_rag"
    else:
        collection_name = "nihr_rag"

    vector_store = ChromaVectorStore(
        collection_name=collection_name,
        persist_directory="./data/chroma_db",
    )

    retriever = ChatbotRetriever(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
    )

    print("Chatbot ready!")
    print("Type 'quit' to exit.")

    while True:
        question = input("\nAsk a question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        try:
            result = retriever.generate_answer(
                question=question,
                n_results=5,
            )

            print("\nAnswer:")
            print(result["answer"])

            print("\nSources:")
            for source in result["sources"]:
                print(f"- {source}")

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()