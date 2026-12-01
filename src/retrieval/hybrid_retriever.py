from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

import logging

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining:

    - Dense semantic retrieval (e.g. Chroma)
    - Sparse lexical retrieval (BM25)

    The final output is always:

        List[Document]

    so that downstream agents can safely use:

        doc.page_content
        doc.metadata
    """

    def __init__(
        self,
        dense_retriever,
        sparse_retriever,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
    ):
        if dense_weight < 0 or sparse_weight < 0:
            raise ValueError("Retriever weights must be non-negative.")

        if dense_weight + sparse_weight == 0:
            raise ValueError(
                "At least one retriever weight must be greater than zero."
            )

        # Normalize weights so they sum to 1
        total_weight = dense_weight + sparse_weight

        self.dense_weight = dense_weight / total_weight
        self.sparse_weight = sparse_weight / total_weight

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever

        self.top_k = top_k

        # Retrieve more candidates than the final number if desired
        self.candidate_k = (
            candidate_k
            if candidate_k is not None
            else max(top_k * 2, top_k)
        )

    # ---------------------------------------------------------
    # Normalisation
    # ---------------------------------------------------------

    @staticmethod
    def _minmax_normalize(
        scores: List[float]
    ) -> List[float]:
        """
        Min-max normalize scores to [0, 1].

        Used primarily for dense/vector scores.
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

    # ---------------------------------------------------------
    # Dense retrieval
    # ---------------------------------------------------------

    def _retrieve_dense(
        self,
        query: str
    ) -> List[Dict[str, Any]]:
        """
        Retrieve candidates from the dense retriever and convert
        them to a common internal structure.

        Expected dense output:
            List[Document]

        The dense retriever should ideally store a relevance score
        or distance in metadata.
        """

        # Depending on  the Chroma wrapper, this method may be
        # retrieve(), invoke(), or search().
        if hasattr(self.dense_retriever, "retrieve"):
            docs = self.dense_retriever.retrieve(
                query,
                k=self.candidate_k
            )

        elif hasattr(self.dense_retriever, "invoke"):
            docs = self.dense_retriever.invoke(
                query,
                k=self.candidate_k
            )

        else:
            raise AttributeError(
                "Dense retriever must provide retrieve() or invoke()."
            )

        if not docs:
            return []

        raw_scores = []

        # -----------------------------------------------------
        # Extract dense score from metadata
        # -----------------------------------------------------

        for doc in docs:
            metadata = doc.metadata or {}

            if "similarity_score" in metadata:
                score = float(
                    metadata["similarity_score"]
                )

            elif "score" in metadata:
                score = float(
                    metadata["score"]
                )

            elif "distance" in metadata:
                # Chroma distance: lower is better.
                distance = float(
                    metadata["distance"]
                )

                score = 1.0 / (1.0 + distance)

            else:
                # If the dense retriever does not expose scores,
                # use reciprocal rank as a fallback.
                score = 0.0

            raw_scores.append(score)

        # If no usable scores were supplied, use rank scores.
        if all(score == 0.0 for score in raw_scores):

            raw_scores = [
                1.0 / (rank + 1)
                for rank in range(len(docs))
            ]

        normalized_scores = self._minmax_normalize(
            raw_scores
        )

        results = []

        for doc, score in zip(
            docs,
            normalized_scores
        ):

            metadata = dict(doc.metadata or {})

            chunk_id = metadata.get(
                "chunk_id"
            )

            # Fallback key if no chunk_id exists
            if not chunk_id:
                chunk_id = (
                    f"dense::{hash(doc.page_content)}"
                )

            results.append({
                "chunk_id": chunk_id,
                "document": doc.page_content,
                "metadata": metadata,
                "vector_score": score,
                "bm25_score": 0.0,
                "retrieved_by_dense": True,
                "retrieved_by_bm25": False,
            })

        return results

    # ---------------------------------------------------------
    # Sparse retrieval
    # ---------------------------------------------------------

    def _retrieve_sparse(
        self,
        query: str
    ) -> List[Dict[str, Any]]:
        """
        Retrieve candidates from BM25.

        Expected sparse retriever output:
        {
            "chunk_id": ...,
            "document": ...,
            "metadata": ...,
            "bm25_score": ...,
            "bm25_score_norm": ...
        }
        """

        results = self.sparse_retriever.search(
            query,
            top_k=self.candidate_k,
            normalize_scores=True
        )

        sparse_candidates = []

        for result in results:

            metadata = dict(
                result.get("metadata", {})
            )

            chunk_id = result.get(
                "chunk_id"
            )

            if not chunk_id:
                chunk_id = (
                    f"sparse::{hash(result['document'])}"
                )

            sparse_candidates.append({
                "chunk_id": chunk_id,
                "document": result["document"],
                "metadata": metadata,
                "vector_score": 0.0,
                "bm25_score": float(
                    result.get(
                        "bm25_score_norm",
                        0.0
                    )
                ),
                "retrieved_by_dense": False,
                "retrieved_by_bm25": True,
            })

        return sparse_candidates

    # ---------------------------------------------------------
    # Fusion
    # ---------------------------------------------------------

    def _fuse_results(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Merge dense and sparse candidates by chunk_id.
        """

        candidates: Dict[str, Dict[str, Any]] = {}

        # Add dense results first
        for item in dense_results:

            chunk_id = item["chunk_id"]

            candidates[chunk_id] = {
                "chunk_id": chunk_id,
                "document": item["document"],
                "metadata": item["metadata"],
                "vector_score": item["vector_score"],
                "bm25_score": 0.0,
                "retrieved_by_dense": True,
                "retrieved_by_bm25": False,
            }

        # Merge sparse results
        for item in sparse_results:

            chunk_id = item["chunk_id"]

            if chunk_id in candidates:

                candidates[chunk_id]["bm25_score"] = (
                    item["bm25_score"]
                )

                candidates[chunk_id]["retrieved_by_bm25"] = True

                # Merge metadata
                candidates[chunk_id][
                    "metadata"
                ].update(
                    item.get("metadata", {})
                )

            else:

                candidates[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document": item["document"],
                    "metadata": item["metadata"],
                    "vector_score": 0.0,
                    "bm25_score": item["bm25_score"],
                    "retrieved_by_dense": False,
                    "retrieved_by_bm25": True,
                }


        # Calculate fused score
        for item in candidates.values():

            item["final_score"] = (
                self.dense_weight
                * item["vector_score"]
                +
                self.sparse_weight
                * item["bm25_score"]
            )

        return sorted(
            candidates.values(),
            key=lambda item: item["final_score"],
            reverse=True
        )

    # ---------------------------------------------------------
    # Public retrieval method
    # ---------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Run dense + sparse retrieval, fuse scores, and return
        LangChain Document objects.

        This is the method your WebsiteRAGAgent should call.
        """

        if not query or not query.strip():
            return []

        final_k = (
            k
            if k is not None
            else self.top_k
        )

        dense_results = self._retrieve_dense(
            query
        )

        sparse_results = self._retrieve_sparse(
            query
        )

        logger.debug(
            "Configured candidate_k: %s",
            self.candidate_k
        )

        logger.debug(
            "Dense candidates retrieved: %s",
            len(dense_results)
        )

        logger.debug(
            "Sparse candidates retrieved: %s",
            len(sparse_results)
        )

        logger.debug(
            "Final top_k: %s",
            final_k
        )

        ranked_results = self._fuse_results(
            dense_results,
            sparse_results
        )

        final_documents = []

        logger.debug(
            "\n=== HYBRID RETRIEVAL RESULTS ===\n"
            "Query: %s",
            query
        )

        for rank, item in enumerate(
            ranked_results[:final_k],
            start=1
        ):

            metadata = dict(
                item.get("metadata", {})
            )

            metadata.update({
                "chunk_id": item["chunk_id"],
                "vector_score": item["vector_score"],
                "bm25_score": item["bm25_score"],
                "final_score": item["final_score"],
                "retrieval_method": "hybrid",
                "retrieved_by_dense": item["retrieved_by_dense"],
                "retrieved_by_bm25": item["retrieved_by_bm25"],
            })

            # ---------------------------------
            # Display retrieval scores
            # ---------------------------------

            logger.debug(
                "\n--- Rank %s ---\n"
                "Chunk ID: %s\n"
                "Dense score: %.4f\n"
                "BM25 score: %.4f\n"
                "Final score: %.4f\n"
                "Content: %s",
                rank,
                item["chunk_id"],
                item["vector_score"],
                item["bm25_score"],
                item["final_score"],
                item["document"][:400].replace("\n", " ")
            )

            # ---------------------------------
            # Convert back to LangChain Document
            # ---------------------------------

            final_documents.append(
                Document(
                    page_content=item["document"],
                    metadata=metadata
                )
            )

        return final_documents



    def retrieve_candidates(self, query: str):
        """
        Return candidates before weighted fusion
        and top-k filtering.
        """

        dense_results = self._retrieve_dense(query)
        sparse_results = self._retrieve_sparse(query)

        candidates = {}

        # Add dense candidates
        for item in dense_results:

            chunk_id = item["chunk_id"]

            candidates[chunk_id] = {
                "chunk_id": chunk_id,
                "document": item["document"],
                "metadata": item.get("metadata", {}),
                "vector_score": float(
                    item.get("vector_score", 0.0)
                ),
                "bm25_score": 0.0,

                # CHANGE 1: Dense retrieval
                "retrieved_by_dense": True,
                "retrieved_by_bm25": False,
            }

        # Merge BM25 candidates
        for item in sparse_results:

            chunk_id = item["chunk_id"]

            if chunk_id in candidates:

                candidates[chunk_id]["bm25_score"] = float(
                    item.get("bm25_score", 0.0)
                )

                # CHANGE 2: Retrieved by both retrievers
                candidates[chunk_id]["retrieved_by_bm25"] = True

            else:

                candidates[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document": item["document"],
                    "metadata": item.get("metadata", {}),
                    "vector_score": 0.0,
                    "bm25_score": float(
                        item.get("bm25_score", 0.0)
                    ),

                    # CHANGE 3: BM25-only retrieval
                    "retrieved_by_dense": False,
                    "retrieved_by_bm25": True,
                }

        return list(candidates.values())