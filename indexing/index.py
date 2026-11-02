from abc import abstractmethod, ABC

from chunking.processor import ChunkingProcessor


class BaseIndex(ABC):
    def __init__(
        self,
        chunking_proc: ChunkingProcessor,
        path: str
    ) -> None:
        self.chunking_proc = chunking_proc
        self.path = path

    @abstractmethod
    def index(self) -> None:
        ...

    @abstractmethod
    def search(self, query: str, k: int) -> None:
        ...
