"""Shared interface for language-specific chunkers."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from langchain_core.documents import Document

OnProcessHook = Callable[[int], None]


class BaseChunker(ABC):
    """Split files of one kind into chunks with stable character offsets."""

    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        """Store the overlap and the maximum chunk length.

        Args:
            default_overlap: Characters repeated between neighbour chunks.
            chunk_size: Maximum number of characters in one chunk.
        """
        self.default_overlap = default_overlap
        self.chunk_size = chunk_size

    @abstractmethod
    def count_files(self, path: str) -> int:
        """Count the files this chunker would split under ``path``.

        Args:
            path: Corpus root to walk.

        Returns:
            Number of matching files.
        """
        ...

    @abstractmethod
    def chunk(
        self,
        path: str,
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        """Split every matching file under ``path``.

        Args:
            path: Corpus root to walk.
            on_process: Called once per file that was considered.

        Returns:
            Chunks with a ``source`` path and a ``start_index``.
        """
        ...

    @abstractmethod
    def chunk_files(
        self,
        file_list: list[str],
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        """Split the files this chunker owns inside ``file_list``.

        Args:
            file_list: Candidate paths. Other suffixes are skipped.
            on_process: Called once per file that was considered.

        Returns:
            Chunks with a ``source`` path and a ``start_index``.
        """
        ...
