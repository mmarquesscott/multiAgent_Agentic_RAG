

class WebsiteRAGAgent:

    def __init__(self, retriever):
        self.retriever = retriever

    def expand_query(self, question):
        if "take part" in question.lower():
            return question + " participant recruitment register volunteer"

        return question

    def retrieve(self, question):
        expanded = self.expand_query(
            question
        )

        return self.retriever.retrieve(
            expanded
        )
    
    def format_docs(self, docs):

        return "\n\n".join(
            f"[Website {i+1}]\n{doc.page_content}"
            for i, doc in enumerate(docs)
        )

    def get_sources(self, docs):

        return [
            doc.metadata
            for doc in docs
        ]
    