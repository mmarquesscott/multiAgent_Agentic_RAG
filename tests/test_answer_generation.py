from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.chatbot_retriever import ChatbotRetriever
from src.vectorstore.chroma_vector_store import ChromaVectorStore


embedding_generator = EmbeddingGenerator()

vector_store = ChromaVectorStore(
    collection_name="nihr_rag",
    persist_directory="./data/chroma_db",
)

retriever = ChatbotRetriever(
    vector_store=vector_store,
    embedding_generator=embedding_generator,
)

result = retriever.generate_answer(
    question="How can I take part in health research?",
    n_results=5,
)

print("Answer:")
print(result["answer"])

print("\nSources:")
for source in result["sources"]:
    print(source)