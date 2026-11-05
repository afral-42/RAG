import uuid

import chromadb
import chromadb.errors
import numpy as np
from langchain_core.documents import Document

from indexing.index import BaseIndex, IndexLoadError
from indexing.retrieved import RetrievedChunks


class ChromaVectorIndex(BaseIndex):
    def __init__(self, collection: chromadb.Collection) -> None:
        self._collection = collection

    @classmethod
    def load_from_disk(
        cls, path: str, collection_name: str = "Codebase"
    ) -> ChromaVectorIndex:
        client = chromadb.PersistentClient(path=path)

        try:
            collection = client.get_collection(name=collection_name)
            return cls(collection=collection)
        except (ValueError, chromadb.errors.NotFoundError):
            raise IndexLoadError

    @classmethod
    def build_from_chunks(
        cls, chunks: list[Document], path: str, collection_name: str = "Codebase"
    ) -> ChromaVectorIndex:
        client = chromadb.PersistentClient(path=path)
        collection = client.get_or_create_collection(name=collection_name)

        documents = [doc.page_content for doc in chunks]
        metadatas = [doc.metadata for doc in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        batch_size = 2000
        for i in range(0, len(documents), batch_size):
            collection.add(
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],  # type: ignore
                ids=ids[i : i + batch_size],
            )

        return cls(collection=collection)

    def search(self, queries: list[str], k: int) -> RetrievedChunks:
        results = self._collection.query(query_texts=queries, n_results=k)
        return RetrievedChunks(
            docs=np.array(results.get("documents")),
            scores=np.array(results.get("distances")),
            metadatas=np.array(results.get("metadatas")),
        )
