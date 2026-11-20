from abc import ABC, abstractmethod
from collections.abc import Callable

from langchain_core.documents import Document

from rag.indexing.retrieved import RetrievedChunks

OnIndexProcessHook = Callable[[int], None]


class IndexLoadError(Exception): ...


class BaseIndex(ABC):
    @classmethod
    @abstractmethod
    def load_from_disk(cls, path: str) -> BaseIndex: ...

    @classmethod
    @abstractmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        path: str,
        on_process: OnIndexProcessHook | None = None,
    ) -> BaseIndex: ...

    @abstractmethod
    def search(self, queries: list[str], k: int) -> RetrievedChunks: ...

    @abstractmethod
    def update(
        self,
        updated_files: list[str],
        chunks: list[Document],
        on_process: OnIndexProcessHook | None = None,
    ) -> None: ...
