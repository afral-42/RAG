from chunking.processor import ChunkingProcessor
from indexing.index import BaseIndex
import bm25s
import json


class BM25Index(BaseIndex):
    def __init__(
        self,
        chunking_proc: ChunkingProcessor,
        path: str
    ) -> None:
        super().__init__(chunking_proc, path)
        self._retriever = None

    def index(self) -> None:
        try:
            self._retriever = bm25s.BM25.load(self.path, load_corpus=True)
        except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
            corpus = [doc.page_content for doc in self.chunking_proc.run()]
            corpus_tokens = bm25s.tokenize(corpus)
            self._retriever = bm25s.BM25(corpus=corpus)
            self._retriever.index(corpus_tokens)

            self._retriever.save(self.path)


    def search(self, query: str, k: int) -> None:
        if self._retriever is None:
            raise RuntimeError("Documents must be indexed before running search")

        query_tokens = bm25s.tokenize(query)
        docs, scores = self._retriever.retrieve(query_tokens, k=k)
        print(f"Best result (score: {scores[0, 0]:.2f}): {docs[0, 0]}")
