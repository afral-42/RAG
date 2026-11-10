from collections import defaultdict

from langchain_core.documents import Document

from indexing.retrieved import RetrievedChunks


class RRFRankingBatch:
    def __init__(self, rank_constant: int = 60) -> None:
        self.rank_constant = rank_constant

    def fuse(
        self, indexed_chunks: list[RetrievedChunks], top_k: int
    ) -> list[list[Document]]:
        if not indexed_chunks:
            return []

        q = len(indexed_chunks[0].docs)

        chunk_scores = [defaultdict(float) for _ in range(q)]
        docs_map: list[dict[str, Document]] = [{} for _ in range(q)]

        for batch in indexed_chunks:
            for i in range(q):
                for j, (doc, metadata) in enumerate(
                    zip(batch.docs[i], batch.metadatas[i])
                ):
                    doc_id = metadata["chunk_id"]

                    if doc_id not in docs_map[i]:
                        docs_map[i][doc_id] = Document(
                            page_content=doc,
                            metadata=dict(metadata),
                        )

                    chunk_scores[i][doc_id] += 1 / (j + self.rank_constant)

        batch_result: list[list[Document]] = []
        for scores, docs in zip(chunk_scores, docs_map):
            sorted_ranking = sorted(
                scores.items(), key=lambda item: item[1], reverse=True
            )
            batch_result.append(
                [docs[doc_id] for doc_id, _ in sorted_ranking][:top_k]
            )

        return batch_result
