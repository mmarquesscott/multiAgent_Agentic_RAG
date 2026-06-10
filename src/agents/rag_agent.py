class RAGAgent:
    def __init__(self, website_retriever, dataset_retriever, acronym_expander=None):
        self.website_retriever = website_retriever
        self.dataset_retriever = dataset_retriever
        self.acronym_expander = acronym_expander

    def choose_source(self, question: str) -> str:
        q = question.lower()

        dataset_keywords = [
            "study", "studies", "isrctn", "recruiting",
            "funder", "trial", "condition", "dataset",
        ]

        website_keywords = [
            "how can i", "register", "take part",
            "be part of research", "account", "website",
        ]

        if any(k in q for k in dataset_keywords):
            return "dataset"

        if any(k in q for k in website_keywords):
            return "website"

        return "both"

    def answer(self, question: str):
        if self.acronym_expander:
            question = self.acronym_expander(question)

        selected_source = self.choose_source(question)

        if selected_source == "dataset":
            result = self.dataset_retriever.generate_answer(question)
            result["selected_source"] = "dataset"
            return result

        if selected_source == "website":
            result = self.website_retriever.generate_answer(question)
            result["selected_source"] = "website"
            return result

        website_answer = self.website_retriever.generate_answer(question)
        dataset_answer = self.dataset_retriever.generate_answer(question)

        return {
            "answer": (
                "Website answer:\n"
                + website_answer["answer"]
                + "\n\nDataset answer:\n"
                + dataset_answer["answer"]
            ),
            "sources": list(
                dict.fromkeys(
                    website_answer["sources"]
                    + dataset_answer["sources"]
                )
            ),
            "selected_source": "both",
        }