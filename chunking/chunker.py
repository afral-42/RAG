from abc import ABC, abstractmethod
from collections.abc import Callable

from langchain_core.documents import Document

OnProcessHook = Callable[[int], None]


class BaseChunker(ABC):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        self.default_overlap = default_overlap
        self.chunk_size = chunk_size

    @abstractmethod
    def count_files(self, path: str) -> int: ...

    @abstractmethod
    def chunk(
        self,
        path: str,
        on_process: OnProcessHook | None = None,
    ) -> list[Document]: ...

    @abstractmethod
    def chunk_files(
        self,
        file_list: list[str],
        on_process: OnProcessHook | None = None,
    ) -> list[Document]: ...
