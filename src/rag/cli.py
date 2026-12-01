"""Python Fire commands for the RAG pipeline."""

import json
import sys
from pathlib import Path
from typing import Any

import uvicorn
from langchain_core.documents import Document
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.chunking.chunker import BaseChunker
from rag.chunking.md_chunker import MarkdownChunker
from rag.chunking.py_chunker import PythonChunker
from rag.evaluation import recall_evaluation
from rag.indexing.bm25 import BM25Index
from rag.indexing.vector import ChromaVectorIndex
from rag.inference import InferenceEngine, InferenceEngineMocked
from rag.mappers import (
    map_answer_result_to_json,
    map_dataset_answers_to_json,
    map_dataset_search_results_to_json,
    map_search_results_to_display,
)
from rag.rag import RAGEngine
from rag.reporters.tqdm import TqdmReporterFactory

MODEL_ID = "Qwen/Qwen3-0.6B"


def _contexts_from_search_results(
    search_results: list[dict[str, Any]],
) -> list[list[Document]]:
    """Read the passages cited by an existing search file.

    Args:
        search_results: Rows of a ``StudentSearchResults`` document.

    Returns:
        Passage text aligned with ``search_results``.
    """
    contexts: list[list[Document]] = []
    for result in search_results:
        documents: list[Document] = []
        for source in result.get("retrieved_sources", []):
            file_path = str(source["file_path"])
            start = int(source["first_character_index"])
            end = int(source["last_character_index"])
            text = Path(file_path).read_text(encoding="utf-8")
            documents.append(
                Document(
                    page_content=text[start:end],
                    metadata={
                        "source": file_path,
                        "start_index": start,
                    },
                )
            )
        contexts.append(documents)
    return contexts


def _load_llm() -> InferenceEngine:
    """Load Qwen3-0.6B for local generation.

    Returns:
        Engine wrapping the loaded tokenizer and model.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
    )
    return InferenceEngine(tokenizer=tokenizer, model=model)


class RagCLI:
    """Commands exposed as ``python -m src <command>``."""

    @staticmethod
    def _build_chunkers(max_chunk_size: int = 2000) -> list[BaseChunker]:
        """Build the Markdown and Python chunkers.

        Args:
            max_chunk_size: Requested chunk length, capped at 2000.

        Returns:
            Chunkers used by the index and search commands.
        """
        capped = min(max_chunk_size, 2000)
        return [
            MarkdownChunker(default_overlap=400, chunk_size=capped),
            PythonChunker(default_overlap=400, chunk_size=capped),
        ]

    def _open_engine(
        self,
        raw_path: str,
        processed_path: str,
        llm: InferenceEngine,
        max_chunk_size: int = 2000,
    ) -> RAGEngine:
        """Load or refresh the indexes and attach ``llm``.

        Args:
            raw_path: Corpus directory.
            processed_path: Directory where indexes are stored.
            llm: Model attached to the engine.
            max_chunk_size: Chunk length used if a file must be split.

        Returns:
            Engine ready to search.
        """
        return RAGEngine.from_path(
            path=raw_path,
            chunkers=self._build_chunkers(max_chunk_size),
            index_classes=[ChromaVectorIndex, BM25Index],
            inference_engine=llm,
            cache_path=processed_path,
            reporter_factory=TqdmReporterFactory(),
        )

    def api(self) -> None:
        """Serve the local HTTP API on ``127.0.0.1:8000``."""
        uvicorn.run("rag.api:app", host="127.0.0.1", port=8000)

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
    ) -> None:
        """Chunk the corpus and persist the indexes.

        Args:
            max_chunk_size: Maximum chunk length, capped at 2000.
            raw_path: Corpus directory to ingest.
            processed_path: Directory where indexes are stored.
        """
        try:
            self._open_engine(
                raw_path,
                processed_path,
                InferenceEngineMocked(),
                max_chunk_size,
            )
            print(f"Ingestion complete! Indices saved under {processed_path}")
        except Exception as e:
            print(f"Indexation error: {e}", file=sys.stderr)
            sys.exit(1)

    def search(
        self,
        query: str,
        k: int = 5,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
    ) -> None:
        """Print the top passages for one question.

        Args:
            query: Question to search.
            k: Number of passages to return.
            raw_path: Corpus directory.
            processed_path: Directory where indexes are stored.
        """
        try:
            if not query:
                raise ValueError("Query error: empty query")
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")

            engine = self._open_engine(
                raw_path,
                processed_path,
                InferenceEngineMocked(),
            )
            output = engine.search([query], k)
            print(map_search_results_to_display(output[0]))

        except Exception as e:
            print(f"Search error: {e}", file=sys.stderr)
            sys.exit(1)

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
    ) -> None:
        """Search every question of a dataset and write the JSON result.

        Args:
            dataset_path: Unanswered or answered dataset JSON.
            k: Number of passages requested per question.
            save_directory: Directory that receives the result file.
            raw_path: Corpus directory.
            processed_path: Directory where indexes are stored.
        """
        try:
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")
            dataset = Path(dataset_path)
            if not dataset.exists():
                raise FileNotFoundError(
                    f"Dataset path introuvable : {dataset_path}"
                )

            with dataset.open("r", encoding="utf-8") as f:
                dataset_data = json.load(f)

            dataset_questions = dataset_data.get("rag_questions", [])

            if not dataset_questions and isinstance(dataset_data, list):
                dataset_questions = dataset_data

            if not dataset_questions:
                raise ValueError("Le dataset est vide ou malformé.")

            queries = [item["question"] for item in dataset_questions]

            engine = self._open_engine(
                raw_path,
                processed_path,
                InferenceEngineMocked(),
            )

            print(
                "Lancement de la recherche pour "
                f"{len(queries)} questions..."
            )
            all_results = engine.search(queries, k)

            output_path = Path(save_directory) / dataset.name

            map_dataset_search_results_to_json(
                dataset_questions=dataset_questions,
                k=k,
                all_results=all_results,
                output_path=str(output_path),
            )

            print(f"Saved student_search_results to {output_path}")

        except Exception as e:
            print(f"Search dataset error: {e}", file=sys.stderr)
            sys.exit(1)

    def answer(
        self,
        query: str,
        k: int,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
        save_file: str = "answer_output.json",
    ) -> None:
        """Answer one question and write the JSON result.

        Args:
            query: Question to answer.
            k: Number of passages placed in the prompt.
            raw_path: Corpus directory.
            processed_path: Directory where indexes are stored.
            save_file: JSON file that receives the answer.
        """
        try:
            if not query:
                raise ValueError("Query error: empty query")
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")

            print("Chargement du moteur RAG et du LLM...")
            engine = self._open_engine(
                raw_path,
                processed_path,
                _load_llm(),
            )

            retrieved_docs_batch = engine.search([query], k)
            generated_answers = engine.answer(
                [query],
                retrieved_docs_batch,
            )

            map_answer_result_to_json(
                query=query,
                k=k,
                results=retrieved_docs_batch[0],
                answer=generated_answers[0],
                output_path=save_file,
            )
            print(f"Réponse sauvegardée dans {save_file}")

        except Exception as e:
            print(f"Answer error: {e}", file=sys.stderr)
            sys.exit(1)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
    ) -> None:
        """Answer each question from the passages stored in a search file.

        Args:
            student_search_results_path: JSON written by ``search_dataset``.
            save_directory: Directory that receives the answered file.
            raw_path: Kept so the corpus location stays a CLI argument.
            processed_path: Kept so the index location stays a CLI argument.
        """
        try:
            results_path = Path(student_search_results_path)
            if not results_path.exists():
                raise FileNotFoundError(
                    f"Fichier introuvable : {student_search_results_path}"
                )

            with results_path.open("r", encoding="utf-8") as f:
                search_data = json.load(f)

            search_results = search_data.get("search_results", [])
            queries = [res["question"] for res in search_results]
            contexts = _contexts_from_search_results(search_results)

            engine = RAGEngine(
                indexes=[],
                llm=_load_llm(),
                path="",
                cache_path="",
                reporter_factory=TqdmReporterFactory(),
            )
            generated_answers = engine.answer(queries, contexts)

            output_path = Path(save_directory) / results_path.name

            map_dataset_answers_to_json(
                original_search_data=search_data,
                generated_answers=generated_answers,
                output_path=str(output_path),
            )
            print(f"Dataset de réponses sauvegardé dans {output_path}")

        except Exception as e:
            print(f"Answer dataset error : {e}", file=sys.stderr)
            sys.exit(1)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Print recall of a search file against an answered dataset.

        Args:
            student_search_results_path: JSON written by ``search_dataset``.
            dataset_path: Answered dataset used as ground truth.
        """
        try:
            print("Lancement de l'évaluation externe...")
            print(f"Fichier étudiant : {student_search_results_path}")
            print(f"Vérité terrain   : {dataset_path}")

            score = recall_evaluation(
                student_search_results_path,
                dataset_path,
            )

            print(f"\n>>> Score Recall (IoU > 0.05) : {score:.2f}% <<<")

        except Exception as e:
            print(f"Evaluate error: {e}", file=sys.stderr)
            sys.exit(1)
