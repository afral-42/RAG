import glob
import os
import uuid

from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from .chunker import BaseChunker, OnProcessHook


class PythonChunker(BaseChunker):
    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        super().__init__(default_overlap, chunk_size)

    def _list_files(self, path: str) -> list[str]:
        return sorted(glob.glob(os.path.join(path, "**/*.py"), recursive=True))

    def count_files(self, path: str) -> int:
        return len(self._list_files(path))

    def chunk(
        self,
        path: str,
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        files = self._list_files(path)

        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap,
            add_start_index=True,
        )

        chunks: list[Document] = []
        for file_path in files:
            directory = os.path.dirname(file_path) or "."
            filename = os.path.basename(file_path)
            documents = GenericLoader.from_filesystem(
                path=directory,
                glob=filename,
                parser=LanguageParser(language="python"),
            ).load()
            new_chunks = text_splitter.split_documents(documents)
            for chunk in new_chunks:
                chunk.metadata["chunk_id"] = str(uuid.uuid6())
            chunks.extend(new_chunks)
            if on_process is not None:
                on_process(1)

        return chunks
