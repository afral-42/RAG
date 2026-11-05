import uuid

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .chunker import BaseChunker


class MarkdownChunker(BaseChunker):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(default_overlap, chunk_size)

    def _get_loader(self, path: str) -> BaseLoader:
        loader = DirectoryLoader(
            path=path, glob=["**/*.md"], silent_errors=True, loader_cls=TextLoader
        )
        return loader

    def chunk(self, path: str) -> list[Document]:
        documents = self._get_loader(path).load()

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ],
        )
        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap,
        )

        blocks = []
        chunks = []
        for document in documents:
            blocks = header_splitter.split_text(document.page_content)
            chunks.extend(text_splitter.split_documents(blocks))
            for chunk in chunks:
                chunk.metadata["chunk_id"] = str(uuid.uuid6())

        return chunks
