import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.chunking.md_chunker import MarkdownChunker
from rag.chunking.py_chunker import PythonChunker
from rag.indexing.bm25 import BM25Index
from rag.indexing.vector import ChromaVectorIndex
from rag.inference import InferenceEngine
from rag.models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from rag.rag import RAGEngine
from rag.reporters.tqdm import TqdmReporterFactory

RAW_PATH = "data/raw/"
PROCESSED_PATH = "data/processed/"
MODEL_ID = "Qwen/Qwen3-0.6B"

engine: RAGEngine


class Query(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, gt=0)


def _chunkers(chunk_size: int) -> list[MarkdownChunker | PythonChunker]:
    return [
        MarkdownChunker(default_overlap=150, chunk_size=chunk_size),
        PythonChunker(default_overlap=200, chunk_size=chunk_size),
    ]


def _build_engine(llm: InferenceEngine) -> RAGEngine:
    return RAGEngine.from_path(
        path=RAW_PATH,
        chunkers=_chunkers(800),
        index_classes=[ChromaVectorIndex, BM25Index],
        inference_engine=llm,
        cache_path=PROCESSED_PATH,
        reporter_factory=TqdmReporterFactory(),
    )


def _sources(documents: list[Document]) -> list[MinimalSource]:
    sources = []
    for doc in documents:
        start = doc.metadata["start_index"]
        sources.append(
            MinimalSource(
                file_path=doc.metadata["source"],
                first_character_index=start,
                last_character_index=start + len(doc.page_content),
            )
        )
    return sources


def _load_llm() -> InferenceEngine:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto")
    return InferenceEngine(tokenizer=tokenizer, model=model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = _build_engine(_load_llm())
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/search")
def search(body: Query) -> StudentSearchResults:
    documents = engine.search([body.query], body.k)[0]
    result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=body.query,
        retrieved_sources=_sources(documents),
    )
    return StudentSearchResults(search_results=[result], k=body.k)


@app.post("/answer")
def answer(body: Query) -> StudentSearchResultsAndAnswer:
    documents = engine.search([body.query], body.k)
    generated = engine.answer([body.query], documents)[0]
    result = MinimalAnswer(
        question_id=str(uuid.uuid4()),
        question=body.query,
        retrieved_sources=_sources(documents[0]),
        answer=generated,
    )
    return StudentSearchResultsAndAnswer(search_results=[result], k=body.k)


def main() -> None:
    uvicorn.run("rag.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
