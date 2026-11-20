import json

import bm25s
import numpy as np
from langchain_core.documents import Document

from rag.indexing.index import BaseIndex, IndexLoadError, OnIndexProcessHook
from rag.indexing.retrieved import RetrievedChunks
import re


class BM25Index(BaseIndex):
    def __init__(self, retriever: bm25s.BM25, path: str) -> None:
        self._retriever = retriever
        self.path = path

    @staticmethod
    def preprocess_for_bm25(text: str, file_path: str = "") -> str:
        path_text = re.sub(r"[/._\-]+", " ", file_path)
        split_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        split_snake = split_camel.replace("_", " ")
        return f"{path_text}\n{text}\n{split_snake}"

    @classmethod
    def load_from_disk(cls, path: str) -> BM25Index:
        try:
            retriever = bm25s.BM25.load(path, load_corpus=True)
            return cls(retriever=retriever, path=path)
        except (FileNotFoundError, json.JSONDecodeError):
            raise IndexLoadError

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        path: str,
        on_process: OnIndexProcessHook | None = None,
    ) -> BM25Index:
        if not chunks:
            raise ValueError(f"No chunks found to index in {path}")
        corpus = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in chunks
        ]

        corpus_tokens = bm25s.tokenize([cls.preprocess_for_bm25(doc.page_content, doc.metadata.get("source", "")) for doc in chunks], stopwords="en")

        retriever = bm25s.BM25(corpus=corpus)
        retriever.index(corpus_tokens)
        retriever.save(path)

        if on_process is not None:
            on_process(len(chunks))

        return cls(retriever=retriever, path=path)

    def search(self, queries: list[str], k: int) -> RetrievedChunks:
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
