from abc import ABC, abstractmethod

from langchain_core.documents import Document

from indexing.retrieved import RetrievedChunks


class IndexLoadError(Exception):
    ...

class BaseIndex(ABC):
    @classmethod
    @abstractmethod
    def load_from_disk(cls, path: str) -> BaseIndex: ...

    @classmethod
    @abstractmethod
    def build_from_chunks(cls, chunks: list[Document], path: str) -> BaseIndex: ...

    @abstractmethod
    def search(self, queries: list[str], k: int) -> RetrievedChunks: ...
