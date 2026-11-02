


from langchain_core.documents.base import Document

from chunking.chunker import BaseChunker


class ChunkingProcessor:
    def __init__(
        self,
        chunkers: list[BaseChunker]
    ) -> None:
        self.chunkers = chunkers

    def run(self) -> list[Document]:
        chunks = []

        for chunker in self.chunkers:
            chunker.load()
            chunker.run()
            chunks.extend(chunker.get_chunks())

        return chunks
