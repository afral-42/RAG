"""Split Markdown files on headings and paragraphs."""

import uuid
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from rag.chunking.chunker import BaseChunker, OnProcessHook


class MarkdownChunker(BaseChunker):
    """Chunker for ``.md`` files."""

    def __init__(
        self,
        default_overlap: int,
        chunk_size: int,
    ) -> None:
        """Store the overlap and the maximum chunk length.

        Args:
            default_overlap: Characters repeated between neighbour chunks.
            chunk_size: Maximum number of characters in one chunk.
        """
        super().__init__(default_overlap, chunk_size)

    def _list_files(self, path: str) -> list[str]:
        """List Markdown files under ``path``.

        Args:
            path: Corpus root to walk.

        Returns:
            Sorted relative paths ending in ``.md``.
        """
        return sorted(str(file) for file in Path(path).rglob("*.md"))

    def count_files(self, path: str) -> int:
        """Count Markdown files under ``path``.

        Args:
            path: Corpus root to walk.

        Returns:
            Number of matching files.
        """
        return len(self._list_files(path))

    def chunk(
        self,
        path: str,
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        """Split every Markdown file under ``path``.

        Args:
            path: Corpus root to walk.
            on_process: Called once per file that was considered.

        Returns:
            Chunks with a ``source`` path and a ``start_index``.
        """
        return self.chunk_files(self._list_files(path), on_process=on_process)

    def chunk_files(
        self,
        file_list: list[str],
        on_process: OnProcessHook | None = None,
    ) -> list[Document]:
        """Split the ``.md`` paths in ``file_list``.

        Args:
            file_list: Candidate paths. Other suffixes are skipped.
            on_process: Called once per file that was considered.

        Returns:
            Chunks whose text matches the source file at ``start_index``.
        """
        text_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap,
            add_start_index=True,
        )

        chunks: list[Document] = []
        for file_path in file_list:
            path = Path(file_path)
            if path.suffix != ".md":
                continue
            if not path.exists():
                if on_process is not None:
                    on_process(1)
                continue

            document = TextLoader(file_path).load()[0]
            new_chunks = text_splitter.split_documents([document])
            for chunk in new_chunks:
                chunk.metadata["chunk_id"] = str(uuid.uuid4())
            chunks.extend(new_chunks)
            if on_process is not None:
                on_process(1)

        return chunks
