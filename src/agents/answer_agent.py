from langchain_openai import ChatOpenAI

class AnswerAgent:
    """Generate final grounded answers from retrieved contexts."""

    def __init__(
        self,
        llm=None,
        model: str = "gpt-4o-mini",
    ):
        self.llm = llm or ChatOpenAI(
            model=model,
            temperature=0,
        )

    def generate(
        self,
        question: str,
        website_context: str = "",
        dataset_context: str = "",
        context_grade: str = "FULL",
    ) -> str:
        prompt = f"""
You are a helpful health research assistant.

Use ONLY the context provided below.

Question:
{question}

Context grade:
{context_grade}

Website context:
{website_context}

Dataset context:
{dataset_context}

Instructions:
- Preserve the user's original intent.
- Judge whether the retrieved context is sufficient to answer the specific question asked.
- For definition questions, an explicit definition or clear explanation of the requested term is sufficient for FULL.
- Do not require unrelated information such as study IDs, funders, eligibility criteria, or recruitment status unless the user asks for it.
- If context_grade is FULL, answer directly.
- If context_grade is PARTIAL, answer what is known and clearly state what cannot be confirmed.
- If context_grade is NONE, say that there is not enough relevant information.
- Do not invent information.
- Mention study IDs, titles, funders, or recruitment status when available.
- Keep the answer clear and concise.

Answer:
"""

        response = self.llm.invoke(prompt)
        return response.content.strip()

    def critique_answer(
        self,
        question: str,
        answer: str,
        website_context: str = "",
        dataset_context: str = "",
    ) -> str:
        prompt = f"""
You are reviewing an answer from a health research RAG system.

Question:
{question}

Website context:
{website_context}

Dataset context:
{dataset_context}

Answer:
{answer}

Critique the answer for:
1. Correctness
2. Faithfulness to the context
3. Clarity
4. Conciseness

If there are no major issues, say:
No major issues.

Critique:
"""

        response = self.llm.invoke(prompt)
        return response.content.strip()

    def revise_answer(
        self,
        question: str,
        answer: str,
        critique: str,
        website_context: str = "",
        dataset_context: str = "",
    ) -> str:
        prompt = f"""
Revise the answer using the critique.

Question:
{question}

Website context:
{website_context}

Dataset context:
{dataset_context}

Original answer:
{answer}

Critique:
{critique}

Rules:
- Use only the provided context.
- Remove unsupported claims.
- Keep the answer concise.
- If information is missing, say what cannot be confirmed.

Revised answer:
"""

        response = self.llm.invoke(prompt)
        return response.content.strip()

    def generate_with_reflection(
        self,
        question: str,
        website_context: str = "",
        dataset_context: str = "",
        context_grade: str = "FULL",
    ) -> dict:
        draft_answer = self.generate(
            question=question,
            website_context=website_context,
            dataset_context=dataset_context,
            context_grade=context_grade,
        )

        critique = self.critique_answer(
            question=question,
            answer=draft_answer,
            website_context=website_context,
            dataset_context=dataset_context,
        )

        final_answer = self.revise_answer(
            question=question,
            answer=draft_answer,
            critique=critique,
            website_context=website_context,
            dataset_context=dataset_context,
        )

        return {
            "answer": final_answer,
            "draft_answer": draft_answer,
            "critique": critique,
        }

    def build_evaluation_record(
        self,
        question: str,
        generated_answer: str,
        website_context: str = "",
        dataset_context: str = "",
        context_grade: str = "FULL",
    ):
        contexts = []

        if website_context.strip():
            contexts.append(website_context)

        if dataset_context.strip():
            contexts.append(dataset_context)

        return {
            "question": question,
            "generated_answer": generated_answer,
            "retrieved_contexts": contexts,
            "website_context": website_context,
            "dataset_context": dataset_context,
            "context_grade": context_grade,
        }
