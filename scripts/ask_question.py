from src.agents.rag_agent import RAGAgent
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.chatbot_retriever import ChatbotRetriever
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():
    print("Loading Agentic RAG chatbot...")

    embedding_generator = EmbeddingGenerator()

    website_store = ChromaVectorStore(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
    )

    dataset_store = ChromaVectorStore(
        collection_name="dataset_rag",
        persist_directory="./data/chroma_db",
    )

    website_retriever = ChatbotRetriever(
        vector_store=website_store,
        embedding_generator=embedding_generator,
    )

    dataset_retriever = ChatbotRetriever(
        vector_store=dataset_store,
        embedding_generator=embedding_generator,
    )

    agent = RAGAgent(
        website_retriever=website_retriever,
        dataset_retriever=dataset_retriever,
    )

    print("Agentic RAG chatbot ready!")
    print("Type 'quit' to exit.")

    while True:
        question = input("\nAsk a question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        result = agent.answer(question)

        print("\nSelected source:")
        print(result.get("selected_source"))

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")
        for source in result.get("sources", []):
            print("-", source)


if __name__ == "__main__":
    main()