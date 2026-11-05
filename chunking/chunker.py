from abc import ABC, abstractmethod

from langchain_core.documents import Document


class BaseChunker(ABC):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        self.default_overlap = default_overlap
        self.chunk_size = chunk_size

    @abstractmethod
    def chunk(self, path: str) -> list[Document]: ...
