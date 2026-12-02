"""Shared interface for lexical and vector indexes."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from langchain_core.documents import Document

from rag.indexing.retrieved import RetrievedChunks

OnIndexProcessHook = Callable[[int], None]


class IndexLoadError(Exception):
    """Raised when a persisted index cannot be read."""


class BaseIndex(ABC):
    """Storage that can be built, updated, loaded, and searched."""

    @classmethod
    @abstractmethod
    def load_from_disk(cls, path: str) -> "BaseIndex":
        """Load an index that was saved under ``path``.

        Args:
            path: Directory that stores the index.

        Returns:
            The loaded index.

        Raises:
            IndexLoadError: The directory has no usable index.
        """
        ...

    @classmethod
    @abstractmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        chunk_path: str,
        path: str,
        on_process: OnIndexProcessHook | None = None,
    ) -> "BaseIndex":
        """Build a new index from chunks and persist it.

        Args:
            chunks: Chunks to insert.
            chunk_path: Corpus path used to produce the chunks.
            path: Directory where the index is written.
            on_process: Called with the number of chunks just indexed.

        Returns:
            The built index.
        """
        ...

    @abstractmethod
    def search(self, queries: list[str], k: int) -> RetrievedChunks:
        """Return the top matches for each query.

        Args:
            queries: Questions to search.
            k: Number of matches kept per question.

        Returns:
            Ranked chunks aligned with ``queries``.
        """
        ...

    @abstractmethod
    def update(
        self,
        updated_files: list[str],
        chunks: list[Document],
        on_process: OnIndexProcessHook | None = None,
    ) -> None:
        """Replace the chunks that belong to the given files.

        Args:
            updated_files: Paths whose previous chunks must be dropped.
            chunks: New chunks for those paths.
            on_process: Called with the number of chunks just indexed.
        """
