import uuid

from langchain_community.document_loaders.base import BaseLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from .chunker import BaseChunker


class PythonChunker(BaseChunker):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(default_overlap, chunk_size)

    def _get_loader(self, path: str) -> BaseLoader:
        loader = GenericLoader.from_filesystem(
            path=path, glob="**/*.py", parser=LanguageParser(language="python")
        )
        return loader

    def chunk(self, path: str) -> list[Document]:
        documents = self._get_loader(path).load()

        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap,
        )

        documents = text_splitter.split_documents(documents)

        for chunk in documents:
            chunk.metadata["chunk_id"] = str(uuid.uuid6())

        return documents
