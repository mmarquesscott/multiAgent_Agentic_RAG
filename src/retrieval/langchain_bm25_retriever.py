from typing import List, Dict, Any, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


class BM25LangChainRetriever:
    """
    BM25 sparse retriever using LangChain, with access to raw BM25 scores.

    Expected chunk attributes:
        - content
        - chunk_id
        - source
        - page_number
        - chunk_index
        - metadata
    """

    def __init__(
        self,
        chunks,
        top_k: int = 5
    ):
        self.chunks = chunks
        self.top_k = top_k

        # Convert DocumentChunk objects to LangChain Documents
        self.documents = self._convert_chunks_to_documents(chunks)

        # Build LangChain BM25 retriever
        self.retriever = BM25Retriever.from_documents(
            self.documents
        )

        self.retriever.k = top_k

    

    def _convert_chunks_to_documents(
        self,
        chunks
    ) -> List[Document]:

        documents = []

        for chunk in chunks:

            metadata = {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }

            if chunk.metadata:
                metadata.update(chunk.metadata)

            documents.append(
                Document(
                    page_content=chunk.content,
                    metadata=metadata
                )
            )

        return documents

    def _tokenize_query(self, query: str) -> List[str]:
        """
        Tokenise query in a way compatible with LangChain's default BM25 preprocessing.
        """

        # LangChain's default preprocessing is essentially whitespace splitting.
        return query.lower().split()

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        normalize_scores: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k chunks and expose raw BM25 scores.

        Returns:
        [
            {
                "chunk_id": "...",
                "document": "...",
                "metadata": {...},
                "source": "bm25",
                "bm25_score": 7.42,
                "bm25_score_norm": 0.91   # optional
            }
        ]
        """

        if not query or not query.strip():
            return []

        k = top_k if top_k is not None else self.top_k

        # -----------------------------
        # 1. Get raw BM25 scores
        # -----------------------------
        query_tokens = self._tokenize_query(query)

        raw_scores = self.retriever.vectorizer.get_scores(
            query_tokens
        )

        # -----------------------------
        # 2. Rank chunks manually
        # -----------------------------
        ranked_indices = sorted(
            range(len(raw_scores)),
            key=lambda i: raw_scores[i],
            reverse=True
        )[:k]

        # -----------------------------
        # 3. Optional min-max normalisation
        # -----------------------------
        normalized_scores = None

        if normalize_scores:
            top_scores = [
                float(raw_scores[i])
                for i in ranked_indices
            ]

            normalized_scores = self._minmax_normalize(
                top_scores
            )

        # -----------------------------
        # 4. Build results
        # -----------------------------
        results = []

        for position, idx in enumerate(ranked_indices):

            doc = self.documents[idx]

            result = {
                "chunk_id": doc.metadata.get("chunk_id"),
                "document": doc.page_content,
                "metadata": doc.metadata,
                "source": "bm25",
                "bm25_score": float(raw_scores[idx])
            }

            if normalize_scores:
                result["bm25_score_norm"] = (
                    normalized_scores[position]
                )

            results.append(result)

        return results

    @staticmethod
    def _minmax_normalize(
        scores: List[float]
    ) -> List[float]:
        """
        Normalize a list of scores to [0, 1].
        """

        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)

        if maximum == minimum:
            return [1.0 for _ in scores]

        return [
            (score - minimum) / (maximum - minimum)
            for score in scores
        ]