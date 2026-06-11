from src.retrieval.langchain_chroma_retriever import (
    LangChainChromaRetriever,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class MultiCollectionRetriever:
    """Retrieve from website, dataset, or both Chroma collections."""

    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        k: int = 5,
    ):
        self.website_retriever = LangChainChromaRetriever(
            collection_name="nihr_rag",
            persist_directory=persist_directory,
            k=k,
        )

        self.dataset_retriever = LangChainChromaRetriever(
            collection_name="dataset_rag",
            persist_directory=persist_directory,
            k=k,
        )

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
        )

        self.prompt = ChatPromptTemplate.from_template(
    """
You are a helpful research assistant specialised in health and care research.

Use ONLY the retrieved document chunks provided below.

WEBSITE CONTEXT:
{website_context}

DATASET CONTEXT:
{dataset_context}

Question:
{question}

Instructions:
- Answer only using the context above.
- If the context contains relevant studies, name them.
- Cite study chunks using their visible ISRCTN number or source row when possible.
- If the answer is not supported by the context, say: "Hmm, I'm not sure."

Answer:
"""
)

    def retrieve_website(self, question: str):
        return self.website_retriever.retrieve(question)

    def retrieve_dataset(self, question: str):
        return self.dataset_retriever.retrieve(question)

    def retrieve_both(self, question: str):
        website_docs = self.retrieve_website(question)
        dataset_docs = self.retrieve_dataset(question)

        return {
            "website": website_docs,
            "dataset": dataset_docs,
        }
    
    def _format_documents(self, docs):

        return "\n\n".join(
            doc.page_content
            for doc in docs
        )    
    
    def answer_question(self, question):

        website_docs = (
            self.retrieve_website(question)
        )

        dataset_docs = (
            self.retrieve_dataset(question)
        )

        website_context = (
            self._format_documents(
                website_docs
            )
        )

        dataset_context = (
            self._format_documents(
                dataset_docs
            )
        )

        messages = self.prompt.format_messages(
            question=question,
            website_context=website_context,
            dataset_context=dataset_context,
        )

            response = self.llm.invoke(
            messages
        )

        return {
            "answer": response.content,
            "website_sources": website_docs,
            "dataset_sources": dataset_docs,
            "website_context": website_context,
            "dataset_context": dataset_context
        }