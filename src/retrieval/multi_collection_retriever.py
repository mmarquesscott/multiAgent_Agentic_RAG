from src.retrieval.langchain_chroma_retriever import (
    LangChainChromaRetriever,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import re
import pandas as pd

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
- If the retrieved context is partially relevant, answer using the information available.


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
    
    def grade_context(self, question: str, context: str) -> bool:
        prompt = f"""
    You are grading whether retrieved context is useful for answering a health research question.

    Question:
    {question}

    Context:
    {context}

    Rules:
    - Treat "open", "ongoing", "recruiting", and "active" as related terms.
    - Treat "CKD", "chronic kidney disease", "kidney disease", and "renal disease" as related terms.
    - Return only one word:

    FULL = the context fully answers the question.
    PARTIAL = the context contains relevant information but does not fully answer the question.
    NONE = the context is unrelated or not useful.
    """

        response = self.llm.invoke(prompt)
        grade = response.content.strip().upper()

        if "FULL" in grade:
            return "FULL"

        if "PARTIAL" in grade:
            return "PARTIAL"

        return "NONE"

    def generate_partial_answer(
        self,
        question: str,
        website_context: str,
        dataset_context: str,
    ) -> str:
        prompt = f"""
    You are a helpful health research assistant.

    The retrieved context is relevant but incomplete.

    Answer the question using only the information available.
    Clearly state what is known and what cannot be confirmed.

    Question:
    {question}

    Website context:
    {website_context}

    Dataset context:
    {dataset_context}

    Partial answer:
    """

        response = self.llm.invoke(prompt)
        return response.content
        
    def rewrite_question(self, question: str) -> str:

        prompt = f"""
    Rewrite this user question into a clear search query for health research studies.

    Rules:
    - Correct obvious typos.
    - Expand unclear terms.
    - Preserve the user's intent.
    - If the user asks whether someone can participate, include eligibility, age group, sex, recruitment status, and condition.

    Original question:
    {question}

    Rewritten search query:
    """

        response = self.llm.invoke(prompt)
        return response.content.strip()
    

    def detect_isrctn(self, question: str):

        match = re.search(
            r"ISRCTN\d{8}",
            question.upper(),
        )

        if match:
            return match.group()

        return None

    def lookup_study_by_id(self, study_id: str, question: str):
        dataset_path = "./data/ISRCTN_studies.csv"

        df = pd.read_csv(dataset_path, low_memory=False)

        match = df[
            df["ISRCTN"].astype(str).str.upper() == study_id.upper()
        ]

        if match.empty:
            return {
                "answer": f"I could not find study {study_id} in the dataset.",
                "website_sources": [],
                "dataset_sources": [],
                "website_context": "",
                "dataset_context": "",
                "rewritten_question": study_id,
                "retry_count": 0,
                "context_grade": "EXACT_LOOKUP_NOT_FOUND",
            }

        row = match.iloc[0]
        q = question.lower()

        if "title" in q:
            value = row.get("Title", "Title not available")
            answer = f"The title of study {study_id} is: {value}"

        elif "fund" in q or "funder" in q or "funded" in q:
            value = row.get("Funder", "Funder not available")
            answer = f"The funder of study {study_id} is: {value}"

        elif "sponsor" in q:
            value = row.get("Sponsor", "Sponsor not available")
            answer = f"The sponsor of study {study_id} is: {value}"

        elif "recruit" in q or "open" in q:
            value = row.get("Recruitment status", "Recruitment status not available")
            answer = f"The recruitment status of study {study_id} is: {value}"

        elif "condition" in q or "health" in q:
            value = row.get("Health condition(s) or problem(s) studied", "Condition not available")
            answer = f"The health condition studied in {study_id} is: {value}"

        else:
            title = row.get("Title", "Title not available")
            funder = row.get("Funder", "Funder not available")
            status = row.get("Recruitment status", "Recruitment status not available")

            answer = (
                f"Study {study_id} is titled: {title}. "
                f"Funder: {funder}. "
                f"Recruitment status: {status}."
            )

        dataset_context = "\n".join(
            f"{col}: {value}"
            for col, value in row.items()
            if pd.notna(value)
        )

        return {
            "answer": answer,
            "website_sources": [],
            "dataset_sources": [],
            "website_context": "",
            "dataset_context": dataset_context,
            "rewritten_question": study_id,
            "retry_count": 0,
            "context_grade": "EXACT_LOOKUP",
        }

    def answer_question(
        self, 
        question,
        max_retries: int = 2,
    ):
        
        current_question = question
        retry_count = 0

        study_id = self.detect_isrctn(current_question)

        if study_id:

            return self.lookup_study_by_id(
                study_id=study_id,
                question=current_question,
            )

        else:

            while retry_count <= max_retries:

                website_docs = (self.retrieve_website(current_question))

                dataset_docs = (self.retrieve_dataset(current_question))

                website_context = (self._format_documents(website_docs))

                dataset_context = (self._format_documents(dataset_docs))

                combined_context = f"""
        WEBSITE CONTEXT:
        {website_context}

        DATASET CONTEXT:
        {dataset_context}
        """
                grade = self.grade_context(
                    question=question,
                    context=combined_context,
                )

                print("GRADE DECISION:", grade)

                if grade == "FULL":
                    messages = self.prompt.format_messages(
                        question=question,
                        website_context=website_context,
                        dataset_context=dataset_context,
                    )

                    response = self.llm.invoke(messages)
                    answer = response.content

                    return {
                        "answer": answer,
                        "website_sources": website_docs,
                        "dataset_sources": dataset_docs,
                        "website_context": website_context,
                        "dataset_context": dataset_context,
                        "rewritten_question": current_question,
                        "retry_count": retry_count,
                        "context_grade": grade,
                    }
                elif grade == "PARTIAL":
                    answer = self.generate_partial_answer(
                    question=question,
                    website_context=website_context,
                    dataset_context=dataset_context,
                    )   
                    return {
                        "answer": answer,
                        "website_sources": website_docs,
                        "dataset_sources": dataset_docs,
                        "website_context": website_context,
                        "dataset_context": dataset_context,
                        "rewritten_question": current_question,
                        "retry_count": retry_count,
                        "context_grade": grade,
                    }
                elif  retry_count < max_retries:
                    retry_count += 1
                    current_question = self.rewrite_question(question)
                    print("Rewritten question:", current_question)

                else:
                    return {
                        "answer": "I could not find enough relevant information in the available sources.",
                        "website_sources": website_docs,
                        "dataset_sources": dataset_docs,
                        "website_context": website_context,
                        "dataset_context": dataset_context,
                        "rewritten_question": current_question,
                        "retry_count": retry_count,
                        "context_grade": grade,
                    }