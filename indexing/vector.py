import uuid

import chromadb
import chromadb.errors
import numpy as np
import torch
from chromadb.api.types import EmbeddingFunction
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.documents import Document

from indexing.index import BaseIndex, IndexLoadError
from indexing.retrieved import RetrievedChunks


class ChromaVectorIndex(BaseIndex):
    def __init__(
        self,
        collection: chromadb.Collection,
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._collection = collection
        self.embedding_model = embedding_model

    @staticmethod
    def _auto_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def _embedding_function(cls, embedding_model: str) -> EmbeddingFunction:
        return SentenceTransformerEmbeddingFunction(
            model_name=embedding_model,
            device=cls._auto_device(),
        )

    @classmethod
    def load_from_disk(
        cls,
        path: str,
        collection_name: str = "Codebase",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> ChromaVectorIndex:
        client = chromadb.PersistentClient(path=path)

        try:
            collection = client.get_collection(
                name=collection_name,
                embedding_function=cls._embedding_function(embedding_model),
            )
            return cls(collection=collection, embedding_model=embedding_model)
        except ValueError, chromadb.errors.NotFoundError:
            raise IndexLoadError

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[Document],
        path: str,
        collection_name: str = "Codebase",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> ChromaVectorIndex:
        client = chromadb.PersistentClient(path=path)
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=cls._embedding_function(embedding_model),
        )

        documents = [doc.page_content for doc in chunks]
        metadatas = [doc.metadata for doc in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        batch_size = 512
        for i in range(0, len(documents), batch_size):
            collection.add(
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],  # type: ignore
                ids=ids[i : i + batch_size],
            )

        return cls(collection=collection, embedding_model=embedding_model)

    def search(self, queries: list[str], k: int) -> RetrievedChunks:
        results = self._collection.query(query_texts=queries, n_results=k)
        return RetrievedChunks(
            docs=np.array(results.get("documents")),
            scores=np.array(results.get("distances")),
            metadatas=np.array(results.get("metadatas")),
        )
