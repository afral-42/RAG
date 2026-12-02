"""BM25 index with path and identifier tokens added at query time."""

import json
import re

import bm25s
import numpy as np
from langchain_core.documents import Document

from rag.indexing.index import BaseIndex, IndexLoadError, OnIndexProcessHook
from rag.indexing.retrieved import RetrievedChunks


class BM25Index(BaseIndex):
    """Lexical index backed by the ``bm25s`` library."""

    def __init__(self, retriever: bm25s.BM25, path: str) -> None:
        """Keep the retriever and the directory it was loaded from.

        Args:
            retriever: Ready-to-query BM25 retriever.
            path: Directory where this index is persisted.
        """
        self._retriever = retriever
        self.path = path

    @staticmethod
    def preprocess_for_bm25(text: str, file_path: str = "") -> str:
        """Add path and split-identifier tokens without editing the source.

        Args:
            text: Original chunk or query text.
            file_path: File the chunk comes from. Empty for a query.

        Returns:
            Text used only for tokenization.
        """
        path_text = re.sub(r"[/._\-]+", " ", file_path)
        split_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        split_snake = split_camel.replace("_", " ")
        return f"{path_text}\n{text}\n{split_snake}"

    @classmethod
    def load_from_disk(cls, path: str) -> "BM25Index":
        """Load a BM25 index saved in ``path``.

        Args:
            path: Directory that stores the BM25 files.

        Returns:
            The loaded index.

        Raises:
            IndexLoadError: The directory has no BM25 index.
        """
        try:
            retriever = bm25s.BM25.load(path, load_corpus=True)
            return cls(retriever=retriever, path=path)
        except (FileNotFoundError, json.JSONDecodeError):
            raise IndexLoadError

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        chunk_path: str,
        path: str,
        on_process: OnIndexProcessHook | None = None,
    ) -> "BM25Index":
        """Tokenize chunks, build the index, and save it.

        Args:
            chunks: Chunks to index. Their text is stored unchanged.
            chunk_path: Corpus path used to produce the chunks.
            path: Directory where the index is written.
            on_process: Called with the number of chunks just indexed.

        Returns:
            The built index.

        Raises:
            ValueError: ``chunks`` is empty.
        """
        if not chunks:
            raise ValueError(f"No chunks found to index in {chunk_path}")
        corpus = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in chunks
        ]

        tokenized = [
            cls.preprocess_for_bm25(
                doc.page_content,
                doc.metadata.get("source", ""),
            )
            for doc in chunks
        ]
        corpus_tokens = bm25s.tokenize(tokenized, stopwords="en")

        retriever = bm25s.BM25(corpus=corpus)
        retriever.index(corpus_tokens)
        retriever.save(path)

        if on_process is not None:
            on_process(len(chunks))

        return cls(retriever=retriever, path=path)

    def search(self, queries: list[str], k: int) -> RetrievedChunks:
        """Return the top BM25 matches for each query.

        Args:
            queries: Questions to search.
            k: Number of matches kept per question.

        Returns:
            Ranked chunks aligned with ``queries``.
        """
        cleaned_queries = [self.preprocess_for_bm25(q) for q in queries]
        query_tokens = bm25s.tokenize(cleaned_queries, stopwords="en")
        results, scores = self._retriever.retrieve(query_tokens, k=k)

        docs_array = np.array(
            [[item["page_content"] for item in row] for row in results]
        )
        metadatas_array = np.array(
            [[item["metadata"] for item in row] for row in results]
        )

        return RetrievedChunks(
            docs=docs_array, scores=scores, metadatas=metadatas_array
        )

    def update(
        self,
        updated_files: list[str],
        chunks: list[Document],
        on_process: OnIndexProcessHook | None = None,
    ) -> None:
        """Drop chunks from ``updated_files`` and index ``chunks``.

        Args:
            updated_files: Paths whose previous chunks must be dropped.
            chunks: Replacement chunks for those paths.
            on_process: Called with the number of chunks just indexed.
        """
        updated = set(updated_files)
        current_corpus = self._retriever.corpus or []
        filtered_corpus = [
            doc
            for doc in current_corpus
            if doc["metadata"].get("source") not in updated
        ]
        new_formatted_chunks = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in chunks
        ]

        updated_corpus = filtered_corpus + new_formatted_chunks

        if not updated_corpus:
            self._retriever = bm25s.BM25(corpus=[])
            return

        corpus_tokens = bm25s.tokenize(
            [
                self.preprocess_for_bm25(
                    doc["page_content"], doc["metadata"].get("source", "")
                )
                for doc in updated_corpus
            ],
            stopwords="en",
        )
        new_retriever = bm25s.BM25(corpus=updated_corpus)
        new_retriever.index(corpus_tokens)
        new_retriever.save(self.path)

        self._retriever = new_retriever

        if on_process is not None:
            on_process(len(chunks))
