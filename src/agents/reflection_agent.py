from langchain_openai import ChatOpenAI

class ReflectionAgent:
    def __init__(
        self,
        llm=None,
        model: str = "gpt-4o-mini",
    ):

        print("ReflectionAgent initialised")

        self.llm = llm or ChatOpenAI(
            model=model,
            temperature=0,
        )

        self.grading_prompt = """
Decide whether the contexts are sufficient to answer the question.

Return ONLY:
FULL
PARTIAL
NONE
"""

        self.rewriting_prompt = """
Rewrite this question to improve retrieval from
health research website pages and study datasets.
"""

    def grade_context(
        self, 
        question: str, 
        website_context: str,
        dataset_context: str,
        ) -> str:
        prompt = f"""
    You are evaluating whether the retrieved context contains enough evidence to answer the question.

    Question:
    {question}

    Website context:
    {website_context}

    Dataset context:
    {dataset_context}

    Determine whether the available context is sufficient to answer the question.

    FULL:
    - The context explicitly answers the question.
    - No important information is missing.

    PARTIAL:
    - The context contains relevant information,
    but some inference would be required.
    - Important details may be missing.

    NONE:
    - The context does not contain enough information
    to answer the question.

    Return ONLY one word:

    FULL
    PARTIAL
    NONE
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