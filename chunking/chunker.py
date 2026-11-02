from abc import abstractmethod, ABC
from zipfile._path import Path
from langchain_core.document_loaders import BaseLoader

from langchain_core.documents import Document


class BaseChunker(ABC):
    def __init__(
        self,
        path: str,
        extensions: set[str],
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        self.path = path
        self.extensions = extensions
        self.default_overlap = default_overlap
        self.chunk_size = chunk_size
        self._documents: list[Document] = []

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def run(self) -> None:
        ...

    def get_chunks(self) -> list[Document]:
        return self._documents
