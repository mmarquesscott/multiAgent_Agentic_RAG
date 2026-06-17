from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.chatbot_retriever import ChatbotRetriever
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():
    embedding_generator = EmbeddingGenerator()

    vector_store = ChromaVectorStore(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
    )

    retriever = ChatbotRetriever(
        vector_store=vector_store,
        embedding_generator=embedding_generator,
    )

    question = "How can I take part in health research?"

    results = retriever.retrieve_context(
        question=question,
        n_results=5,
    )

    print("Retrieved context:")
    print(results)


if __name__ == "__main__":
    main()