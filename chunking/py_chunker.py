from dataclasses import field
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from .chunker import BaseChunker
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser


class PythonChunker(BaseChunker):
    def __init__(
        self,
        path: str,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(path, {"py"}, default_overlap, chunk_size)

    def load(self) -> None:
        loader = GenericLoader.from_filesystem(
            path=self.path,
            glob="**/*.py",
            parser=LanguageParser(
                language=Language.PYTHON
            )
        )
        self._documents = loader.load()

    def run(self) -> None:
        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap
        )

        self._documents = text_splitter.split_documents(self._documents)
