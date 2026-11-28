from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings



class LangChainChromaRetriever:
    """LangChain wrapper around an existing Chroma collection."""

    def __init__(
        self,
        collection_name: str,
        persist_directory: str = "./data/chroma_db",
        embedding_model: str = "text-embedding-3-small",
        k: int = 5,
        search_type: str = "similarity",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
        )

        self.retriever = self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )

    def retrieve(self, question: str):
        return self.retriever.invoke(question)