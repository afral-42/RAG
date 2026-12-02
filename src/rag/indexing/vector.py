"""Dense index built with Chroma and a small CPU embedding model."""

import uuid
from pathlib import Path
from typing import Any, cast

import chromadb
import chromadb.errors
import numpy as np
import torch
from chromadb.api.types import Embeddable, EmbeddingFunction, Where
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)
from langchain_core.documents import Document

from rag.indexing.index import BaseIndex, IndexLoadError, OnIndexProcessHook
from rag.indexing.retrieved import RetrievedChunks

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class ChromaVectorIndex(BaseIndex):
    """Vector index stored in a persistent Chroma collection."""

    def __init__(
        self,
        collection: chromadb.Collection,
        embedding_fn: EmbeddingFunction[Embeddable],
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        """Keep the collection and the function that embeds text.

        Args:
            collection: Open Chroma collection.
            embedding_fn: Function used to embed documents and queries.
            embedding_model: Name of the sentence-transformer model.
        """
        self._collection = collection
        self._embedding_fn = embedding_fn
        self.embedding_model = embedding_model

    @staticmethod
    def _auto_device() -> str:
        """Pick the device used to compute embeddings.

        Returns:
            ``cuda``, ``mps``, or ``cpu``, in that order of preference.
        """
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def _embedding_function(
        cls,
        embedding_model: str,
    ) -> EmbeddingFunction[Embeddable]:
        """Build a normalized embedding function for ``embedding_model``.

        Args:
            embedding_model: Hugging Face model name.

        Returns:
            Embedding function configured for this process.
        """
        return cast(
            EmbeddingFunction[Embeddable],
            SentenceTransformerEmbeddingFunction(
                model_name=embedding_model,
                device=cls._auto_device(),
                normalize_embeddings=True,
            ),
        )

    @classmethod
    def load_from_disk(
        cls,
        path: str,
        collection_name: str = "Codebase",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> "ChromaVectorIndex":
        """Open a Chroma collection that was saved under ``path``.

        Args:
            path: Directory that stores ``chroma.sqlite3``.
            collection_name: Name of the collection to open.
            embedding_model: Model used to embed queries.

        Returns:
            The loaded index.

        Raises:
            IndexLoadError: The database or the collection is missing.
        """
        chroma_db_file = Path(path) / "chroma.sqlite3"

        if not chroma_db_file.exists():
            raise IndexLoadError("ChromaDB index not found on disk")

        client = chromadb.PersistentClient(path=path)
        embedding_fn = cls._embedding_function(embedding_model)

        try:
            collection = client.get_collection(
                name=collection_name,
                embedding_function=embedding_fn,
            )
            return cls(
                collection=collection,
                embedding_fn=embedding_fn,
                embedding_model=embedding_model,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            raise IndexLoadError

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        chunk_path: str,
        path: str,
        on_process: OnIndexProcessHook | None = None,
        collection_name: str = "Codebase",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> "ChromaVectorIndex":
        """Embed chunks into a new or existing Chroma collection.

        Args:
            chunks: Chunks to insert. Stored text stays unchanged.
            chunk_path: Corpus path used to produce the chunks.
            path: Directory where the database is written.
            on_process: Called with the size of each inserted batch.
            collection_name: Name of the collection to fill.
            embedding_model: Model used to embed the chunks.

        Returns:
            The built index.

        Raises:
            ValueError: ``chunks`` is empty.
        """
        if not chunks:
            raise ValueError(f"No chunks found to index in {chunk_path}")
        client = chromadb.PersistentClient(path=path)
        embedding_fn = cls._embedding_function(embedding_model)
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        index = cls(
            collection=collection,
            embedding_fn=embedding_fn,
            embedding_model=embedding_model,
        )
        index._add_chunks(chunks, on_process=on_process)
        return index

    def _add_chunks(
        self,
        chunks: list[Document],
        on_process: OnIndexProcessHook | None = None,
    ) -> None:
        """Embed and insert chunks in batches of 512.

        Args:
            chunks: Chunks to add. Embeddings include the file path.
            on_process: Called with the size of each inserted batch.
        """
        documents = [doc.page_content for doc in chunks]
        texts_to_embed = [
            f"File: {doc.metadata.get('source', '')}\n{doc.page_content}"
            for doc in chunks
        ]
        metadatas = [doc.metadata for doc in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        batch_size = 512
        for i in range(0, len(documents), batch_size):
            batch_end = min(i + batch_size, len(documents))
            batch_embeddings = self._embedding_fn(texts_to_embed[i:batch_end])
            self._collection.add(
                documents=documents[i:batch_end],
                embeddings=batch_embeddings,
                metadatas=cast(Any, metadatas[i:batch_end]),
                ids=ids[i:batch_end],
            )
            if on_process is not None:
                on_process(batch_end - i)

    def search(self, queries: list[str], k: int) -> RetrievedChunks:
        """Return the nearest chunks for each query.

        Args:
            queries: Questions to search. Each one is prefixed for BGE.
            k: Number of matches kept per question.

        Returns:
            Ranked chunks aligned with ``queries``.
        """
        prefixed_queries = [f"{BGE_QUERY_PREFIX}{q}" for q in queries]
        results = self._collection.query(
            query_texts=prefixed_queries,
            n_results=k,
        )
        return RetrievedChunks(
            docs=np.array(results.get("documents")),
            scores=np.array(results.get("distances")),
            metadatas=np.array(results.get("metadatas")),
        )

    def update(
        self,
        updated_files: list[str],
        chunks: list[Document],
        on_process: OnIndexProcessHook | None = None,
    ) -> None:
        """Delete chunks from ``updated_files`` and insert ``chunks``.

        Args:
            updated_files: Paths whose previous chunks must be dropped.
            chunks: Replacement chunks for those paths.
            on_process: Called with the size of each inserted batch.
        """
        if updated_files:
            where = cast(Where, {"source": {"$in": updated_files}})
            self._collection.delete(where=where)
        if chunks:
            self._add_chunks(chunks, on_process=on_process)
