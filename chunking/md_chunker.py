from dataclasses import field
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, MarkdownTextSplitter
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from .chunker import BaseChunker


class MarkdownChunker(BaseChunker):
    def __init__(
        self,
        path: str,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(path, {"md"}, default_overlap, chunk_size)

    def load(self) -> None:
        loader = DirectoryLoader(
            path=self.path,
            glob=[f"**/*.{extension}" for extension in self.extensions],
            silent_errors=True,
            loader_cls=TextLoader
        )
        self._documents = loader.load()

    def run(self) -> None:
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")
            ],
        )
        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap
        )

        blocks = []
        chunks = []
        for document in self._documents:
            blocks = header_splitter.split_text(document.page_content)
            chunks.extend(text_splitter.split_documents(blocks))

        self._documents = chunks
