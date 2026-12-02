"""Orchestrate chunking, hybrid retrieval, and answer generation."""

from langchain_core.documents import Document

from rag.chunking.chunker import BaseChunker
from rag.indexing.index import BaseIndex, IndexLoadError
from rag.indexing.rrf import RRFRankingBatch
from rag.indexing.state import get_files_to_index, save_index_state
from rag.inference import InferenceEngine
from rag.reporters import ReporterFactory


class RAGEngine:
    """Search a persisted index and answer from the retrieved passages."""

    def __init__(
        self,
        indexes: list[BaseIndex],
        llm: InferenceEngine,
        path: str,
        cache_path: str,
        reporter_factory: ReporterFactory | None = None,
    ) -> None:
        """Wire the indexes, the model, and the progress reporters.

        Args:
            indexes: Indexes searched together. The first is the vector one.
            llm: Model used to phrase answers. Unused while searching.
            path: Corpus root this engine was opened against.
            cache_path: Directory that stores the indexes.
            reporter_factory: Factory used for progress bars.
        """
        self.indexes = indexes
        self.llm = llm
        self.rrf = RRFRankingBatch(rank_constant=60, weights=[1.0, 1.0])
        self.path = path
        self.cache_path = cache_path
        self.reporter_factory = reporter_factory or ReporterFactory()
        self.system = {
            "role": "system",
            "content": (
                "You are a helpful coding assistant. "
                "Answer the question using ONLY the provided context. "
                "If the answer is not in the context, say you don't know."
            ),
        }

    def search(self, queries: list[str], k: int = 20) -> list[list[Document]]:
        """Return the fused top passages for each query.

        Args:
            queries: Questions to search.
            k: Number of passages kept per question.

        Returns:
            Fused documents, one list per query.
        """
        ranked = [index.search(queries, k=k) for index in self.indexes]
        return self.rrf.fuse(ranked, top_k=k)

    def _enrich_queries(
        self, queries: list[str], documents: list[list[Document]]
    ) -> list[str]:
        """Build one prompt per question from its passages.

        Args:
            queries: Questions to answer.
            documents: Passages aligned with ``queries``.

        Returns:
            Prompts ready for the language model.
        """
        messages = []
        for query, docs in zip(queries, documents):
            context = "\n---\n".join(doc.page_content for doc in docs)
            messages.append(
                [
                    self.system,
                    {
                        "role": "user",
                        "content": (
                            f"CONTEXT:\n{context}\n\nQUESTION: {query}"
                        ),
                    },
                ]
            )

        return self.llm.build_prompts(messages)

    def answer(
        self, queries: list[str], documents: list[list[Document]]
    ) -> list[str]:
        """Generate one answer per question from the given passages.

        Args:
            queries: Questions to answer.
            documents: Passages aligned with ``queries``.

        Returns:
            Answer text, in the same order as ``queries``.
        """
        prompts = self._enrich_queries(queries, documents)
        task = self.reporter_factory.create_inference_task(len(prompts))
        try:
            return self.llm.generate(prompts, on_process=task.process)
        finally:
            task.close()

    @staticmethod
    def chunk_path(
        path: str,
        chunkers: list[BaseChunker],
        reporter_factory: ReporterFactory | None = None,
    ) -> list[Document]:
        """Split every file under ``path`` that a chunker accepts.

        Args:
            path: Corpus root to walk.
            chunkers: Chunkers applied to that tree.
            reporter_factory: Factory used for the chunking bar.

        Returns:
            Chunks produced by every chunker.
        """
        reporter_factory = reporter_factory or ReporterFactory()
        total = sum(chunker.count_files(path) for chunker in chunkers)
        task = reporter_factory.create_chunk_task(total)

        try:
            chunks: list[Document] = []
            for chunker in chunkers:
                chunks.extend(chunker.chunk(path, on_process=task.process))
            return chunks
        finally:
            task.close()

    @staticmethod
    def chunk_files(
        files: list[str],
        chunkers: list[BaseChunker],
        reporter_factory: ReporterFactory | None = None,
    ) -> list[Document]:
        """Split an explicit list of files.

        Args:
            files: File paths to split.
            chunkers: Chunkers that each skip files they do not own.
            reporter_factory: Factory used for the chunking bar.

        Returns:
            Chunks produced by every chunker.
        """
        reporter_factory = reporter_factory or ReporterFactory()
        total = len(files)
        task = reporter_factory.create_chunk_task(total)

        try:
            chunks: list[Document] = []
            for chunker in chunkers:
                chunks.extend(
                    chunker.chunk_files(
                        files,
                        on_process=task.process,
                    )
                )
            return chunks
        finally:
            task.close()

    @classmethod
    def from_path(
        cls,
        path: str,
        chunkers: list[BaseChunker],
        index_classes: list[type[BaseIndex]],
        inference_engine: InferenceEngine,
        cache_path: str = "data/processed",
        reporter_factory: ReporterFactory | None = None,
    ) -> "RAGEngine":
        """Load the indexes, rebuilding only the files that changed.

        Args:
            path: Corpus root to index.
            chunkers: Chunkers used when a file must be split again.
            index_classes: Index types to load or build, in fusion order.
            inference_engine: Model attached to the returned engine.
            cache_path: Directory that stores the indexes.
            reporter_factory: Factory used for progress bars.

        Returns:
            An engine ready to search ``path``.
        """
        reporter_factory = reporter_factory or ReporterFactory()
        indexes: list[BaseIndex] = []
        updated_files, index_state = get_files_to_index(path, cache_path)
        updated_chunks: list[Document] | None = None
        full_chunks: list[Document] | None = None

        for index_cls in index_classes:
            try:
                index = index_cls.load_from_disk(cache_path)
                if updated_files:
                    if updated_chunks is None:
                        updated_chunks = cls.chunk_files(
                            updated_files,
                            chunkers,
                            reporter_factory=reporter_factory,
                        )
                    task = reporter_factory.create_index_task(
                        len(updated_chunks), index_cls.__name__
                    )
                    try:
                        index.update(
                            updated_files,
                            updated_chunks,
                            on_process=task.process,
                        )
                    finally:
                        task.close()
                indexes.append(index)
            except IndexLoadError:
                if full_chunks is None:
                    full_chunks = cls.chunk_path(
                        path, chunkers, reporter_factory=reporter_factory
                    )

                task = reporter_factory.create_index_task(
                    len(full_chunks), index_cls.__name__
                )
                try:
                    index = index_cls.build_from_chunks(
                        chunks=full_chunks,
                        chunk_path=path,
                        path=cache_path,
                        on_process=task.process,
                    )
                finally:
                    task.close()
                indexes.append(index)

        save_index_state(cache_path, index_state)

        return cls(
            indexes=indexes,
            llm=inference_engine,
            path=path,
            cache_path=cache_path,
            reporter_factory=reporter_factory,
        )
