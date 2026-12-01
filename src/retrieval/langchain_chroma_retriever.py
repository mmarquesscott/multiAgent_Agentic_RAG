from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


from typing import Optional, List
from langchain_core.documents import Document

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
        self.embedding_model = embedding_model

        # Store the default candidate count
        self.k = k

        self.search_type = search_type

        if search_type != "similarity":
            raise ValueError(
                "Only similarity search is supported."
            )

        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
        )

    def retrieve(
        self,
        question: str,
        k: Optional[int] = None
    ) -> List[Document]:

        # Use the supplied k or the default value
        final_k = k if k is not None else self.k

        results = self.vector_store.similarity_search_with_score(
            question,
            k=final_k
        )

        documents = []

        for doc, distance in results:

            metadata = dict(doc.metadata or {})

            metadata.pop("score", None)
            metadata.pop("similarity_score", None)

            # Validate original document ID
            if not doc.id:
                raise ValueError(
                    "Missing Chroma document identifier."
                )

            # Preserve the original Chroma document identifier
            metadata["chunk_id"] = doc.id

            # Preserve the original Chroma distance
            metadata["distance"] = float(distance)

            documents.append(
                Document(
                    id=doc.id,
                    page_content=doc.page_content,
                    metadata=metadata
                )
            )

        return documents