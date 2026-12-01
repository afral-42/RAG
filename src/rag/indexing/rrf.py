"""Fuse several ranked lists with reciprocal rank fusion."""

from collections import defaultdict

from langchain_core.documents import Document

from rag.indexing.retrieved import RetrievedChunks


class RRFRankingBatch:
    """Merge one ranked list per index for a batch of queries."""

    def __init__(
        self,
        rank_constant: int = 60,
        weights: list[float] | None = None,
    ) -> None:
        """Store the fusion constant and the per-index weights.

        Args:
            rank_constant: Constant added to each 1-based rank.
            weights: Weight of each index, in the same order as the lists.
        """
        self.rank_constant = rank_constant
        self.weights = weights

    def fuse(
        self, indexed_chunks: list[RetrievedChunks], top_k: int
    ) -> list[list[Document]]:
        """Fuse ranked lists and keep the best passages.

        Args:
            indexed_chunks: One batch of results per index.
            top_k: Number of fused passages kept per query.

        Returns:
            Fused documents, one list per query.
        """
        if not indexed_chunks:
            return []

        weights = self.weights or [1.0] * len(indexed_chunks)
        if len(weights) != len(indexed_chunks):
            weights = [1.0] * len(indexed_chunks)

        q = len(indexed_chunks[0].docs)

        chunk_scores: list[dict[str, float]] = [
            defaultdict(float) for _ in range(q)
        ]
        docs_map: list[dict[str, Document]] = [{} for _ in range(q)]

        for weight, batch in zip(weights, indexed_chunks):
            for i in range(q):
                pairs = zip(batch.docs[i], batch.metadatas[i])
                for j, (doc, metadata) in enumerate(pairs):
                    doc_id = metadata["chunk_id"]

                    if doc_id not in docs_map[i]:
                        docs_map[i][doc_id] = Document(
                            page_content=doc,
                            metadata=dict(metadata),
                        )

                    chunk_scores[i][doc_id] += weight / (
                        j + 1 + self.rank_constant
                    )

        batch_result: list[list[Document]] = []
        for scores, docs in zip(chunk_scores, docs_map):
            sorted_ranking = sorted(
                scores.items(), key=lambda item: item[1], reverse=True
            )
            ranked_ids = [doc_id for doc_id, _ in sorted_ranking]
            batch_result.append(
                [docs[doc_id] for doc_id in ranked_ids[:top_k]]
            )

        return batch_result
