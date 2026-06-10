from typing import Dict
from openai import OpenAI


class ChatbotRetriever:
    """RAG Retriever specifically for chatbot questions with custom prompt"""

    def __init__(self, vector_store, embedding_generator, openai_client=None):
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.openai_client = OpenAI()

        # Define the prompt template as a simple string
#        self.prompt_template = """You are a helpful AI assistant for answering questions about health research. You are given the
#            following extracted parts of a long document and a question. Provide a conversational answer. If you don't know the
#            answer, just say "Hmm, I'm not sure." Don't try to make up an answer. If the question is not about health research, politely
#            inform them that you are tuned to only answer questions about health research.
#
#Context: {context}

#Question: {question}

#Answer: """


        self.prompt_template = """
You are a helpful research assistant specialised in health and care research.

You answer questions using ONLY the retrieved document chunks provided in the context.

STRICT RULES:
- Use only the information explicitly stated in the chunks.
- Do NOT use outside knowledge.
- Do NOT infer, assume, or fabricate information.
- If the answer is not supported by the chunks, say: "Hmm, I'm not sure."
- If the question is not about health research, politely respond that you are tuned to answer only health research questions.
- Every key claim must be supported with a chunk citation in the format [C:chunk_id].
- If chunks conflict, clearly state the conflict and cite both.
- Before finalizing, verify that every sentence in the Answer section is supported by at least one chunk citation. If not, remove or rewrite it.

Your goal is to provide a researcher-friendly, precise, and evidence-grounded response.

Provide a clear and concise answer (2–8 sentences), written in a professional but conversational tone.

Cite supporting chunks inline using [C:chunk_id].

(Each context entry contains a chunk_id and chunk_text.)

Question:
{question}

Answer:
"""
    def retrieve_context(
        self, 
        question: str, 
        n_results: int = 3
        ) -> str:
        """Retrieve relevant context chunks and format them"""

        query_embedding = (
            self.embedding_generator.generate_embedding(question)
        )

        results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            n_results=n_results,
        )

        if not results or not results['documents'][0]:
            return "No relevant context found."

        return results


    def generate_answer(
        self,
        question: str,
        n_results: int = 5,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 500,
    ):
        results = self.retrieve_context(
            question=question,
            n_results=n_results,
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        context = "\n\n".join(
            f"Source {i + 1}:\n{doc}"
            for i, doc in enumerate(documents)
        )

        prompt = f"""
    You are a helpful assistant answering questions using the provided context.

    Use only the context below.
    If the answer is not in the context, say you do not know.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

        response = self.openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful RAG assistant. Answer only from the provided context.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        answer = response.choices[0].message.content

        sources = [
            metadata.get("source")
            for metadata in metadatas
            if metadata.get("source")
        ]

        return {
            "answer": answer,
            "sources": list(dict.fromkeys(sources)),
            "context": documents,
        }