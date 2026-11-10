import glob
import os
import uuid

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .chunker import BaseChunker, OnProcessHook


class MarkdownChunker(BaseChunker):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(default_overlap, chunk_size)

    def _list_files(self, path: str) -> list[str]:
        return sorted(glob.glob(os.path.join(path, "**/*.md"), recursive=True))

    def count_files(self, path: str) -> int:
        return len(self._list_files(path))

    def chunk(
        self,
        path: str,
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        files = self._list_files(path)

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

        chunks: list[Document] = []
        for file_path in files:
            document = TextLoader(file_path).load()[0]
            blocks = header_splitter.split_text(document.page_content)
            new_chunks = text_splitter.split_documents(blocks)
            for chunk in new_chunks:
                chunk.metadata["chunk_id"] = str(uuid.uuid4())
            chunks.extend(new_chunks)
            if on_process is not None:
                on_process(1)

        return chunks
