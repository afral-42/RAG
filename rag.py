from langchain_core.documents import Document

from chunking.chunker import BaseChunker
from indexing.index import BaseIndex, IndexLoadError
from indexing.rrf import RRFRankingBatch
from inference import InferenceEngine


class RAGEngine:
    def __init__(
        self, indexes: list[BaseIndex], llm: InferenceEngine, path: str, cache_path: str
    ) -> None:
        self.indexes = indexes
        self.llm = llm
        self.rrf = RRFRankingBatch(rank_constant=60)
        self.cache_path = cache_path
        self.system = (
            {
                "role": "system",
                "content": (
                    "You are a helpful coding assistant. "
                    "Answer the question using ONLY the provided context. "
                    "If the answer is not in the context, say you don't know."
                )
            },
        )

    def _enrich_queries(self, queries: list[str], k: int = 20) -> list[str]:
        k_relevants = []
        for index in self.indexes:
            k_relevants.append(index.search(queries, k=k))

        final_fusion = self.rrf.fuse(k_relevants, top_k=k)

        messages = []
        for query, docs in zip(queries, final_fusion):
            context = "\n---\n".join(docs)
            messages.append(
                [
                    self.system,
                    {
                        "role": "user",
                        "content": f"CONTEXT:\n{context}\n\nQUESTION: {query}",
                    },
                ]
            )

        return self.llm.build_prompts(messages)

    def search(self, queries: list[str], k: int = 20) -> list[str]:
        prompts = self._enrich_queries(queries, k)

        return self.llm.generate(prompts)

    @staticmethod
    def chunk_path(path: str, chunkers: list[BaseChunker]) -> list[Document]:
        chunks = []
        for chunker in chunkers:
            chunks.extend(chunker.chunk(path))

        return chunks

    @classmethod
    def from_path(
        cls,
        path: str,
        chunkers: list[BaseChunker],
        index_classes: list[type[BaseIndex]],
        inference_engine: InferenceEngine,
        cache_path: str = "data/processed",
    ) -> RAGEngine:
        chunks: list[Document] = []
        indexes: list[BaseIndex] = []

        for index_cls in index_classes:
            try:
                index = index_cls.load_from_disk(cache_path)
                indexes.append(index)
            except IndexLoadError:
                if not chunks:
                    chunks = cls.chunk_path(path, chunkers)

                index = index_cls.build_from_chunks(chunks, cache_path)
                indexes.append(index)

        return cls(
            indexes=indexes, llm=inference_engine, path=path, cache_path=cache_path
        )
