import json
import os
import sys

import fire
from transformers import AutoModelForCausalLM, AutoTokenizer

from chunking.md_chunker import MarkdownChunker
from chunking.py_chunker import PythonChunker
from evaluation import recall_evaluation
from indexing.bm25 import BM25Index
from indexing.vector import ChromaVectorIndex
from inference import InferenceEngine, InferenceEngineMocked
from mappers import (
    map_answer_result_to_json,
    map_dataset_answers_to_json,
    map_dataset_search_results_to_json,
    map_search_result_to_json,
)
from rag import RAGEngine
from reporters.tqdm import TqdmReporterFactory


class RagCLI:
    def index(
        self,
        max_chunk_size: int = 2000,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
    ) -> None:
        try:
            RAGEngine.from_path(
                path=raw_path,
                chunkers=[
                    MarkdownChunker(default_overlap=150, chunk_size=max_chunk_size),
                    PythonChunker(default_overlap=200, chunk_size=max_chunk_size),
                ],
                index_classes=[ChromaVectorIndex, BM25Index],
                inference_engine=InferenceEngineMocked(),
                cache_path=processed_path,
                reporter_factory=TqdmReporterFactory(),
            )
        except Exception as e:
            print(f"Indexation error: {e}", file=sys.stderr)
            sys.exit(1)

    def search(
        self,
        query: str,
        k: int,
        raw_path: str = "data/raw/",
        processed_path: str = "data/processed/",
        save_directory: str = "search_output.json",
    ) -> None:
        try:
            if not query:
                raise ValueError("Query error: empty query")
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")

            engine = RAGEngine.from_path(
                path=raw_path,
                chunkers=[
                    MarkdownChunker(default_overlap=150, chunk_size=800),
                    PythonChunker(default_overlap=200, chunk_size=800),
                ],
                index_classes=[ChromaVectorIndex, BM25Index],
                inference_engine=InferenceEngineMocked(),
                cache_path=processed_path,
                reporter_factory=TqdmReporterFactory(),
            )
            output = engine.search([query], k)
            map_search_result_to_json(query, k, output[0], save_directory)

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
        try:
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset path introuvable : {dataset_path}")

            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset_data = json.load(f)

            dataset_questions = dataset_data.get("rag_questions", [])

            if not dataset_questions and isinstance(dataset_data, list):
                dataset_questions = dataset_data

            if not dataset_questions:
                raise ValueError("Le dataset est vide ou malformé.")

            queries = [item["question"] for item in dataset_questions]

            engine = RAGEngine.from_path(
                path=raw_path,
                chunkers=[
                    MarkdownChunker(default_overlap=150, chunk_size=800),
                    PythonChunker(default_overlap=200, chunk_size=800),
                ],
                index_classes=[ChromaVectorIndex, BM25Index],
                inference_engine=InferenceEngineMocked(),
                cache_path=processed_path,
                reporter_factory=TqdmReporterFactory(),
            )

            print(f"Lancement de la recherche pour {len(queries)} questions...")
            all_results = engine.search(queries, k)

            file_name = os.path.basename(dataset_path)
            output_path = os.path.join(save_directory, file_name)

            map_dataset_search_results_to_json(
                dataset_questions=dataset_questions,
                k=k,
                all_results=all_results,
                output_path=output_path,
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
        try:
            if not query:
                raise ValueError("Query error: empty query")
            if k <= 0:
                raise ValueError("Query error: K must not be negative or 0")

            print("Chargement du moteur RAG et du LLM...")
            model_id = "Qwen/Qwen3-0.6B"
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
            llm = InferenceEngine(tokenizer=tokenizer, model=model)

            engine = RAGEngine.from_path(
                path=raw_path,
                chunkers=[
                    MarkdownChunker(default_overlap=150, chunk_size=800),
                    PythonChunker(default_overlap=200, chunk_size=800),
                ],
                index_classes=[ChromaVectorIndex, BM25Index],
                inference_engine=llm,
                cache_path=processed_path,
                reporter_factory=TqdmReporterFactory(),
            )

            retrieved_docs_batch = engine.search([query], k)
            generated_answers = engine.answer([query], retrieved_docs_batch)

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
        try:
            if not os.path.exists(student_search_results_path):
                raise FileNotFoundError(
                    f"Fichier introuvable : {student_search_results_path}"
                )

            with open(student_search_results_path, "r", encoding="utf-8") as f:
                search_data = json.load(f)

            search_results = search_data.get("search_results", [])
            k = search_data.get("k", 5)
            queries = [res["question"] for res in search_results]

            model_id = "Qwen/Qwen3-0.6B"
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
            llm = InferenceEngine(tokenizer=tokenizer, model=model)

            engine = RAGEngine.from_path(
                path=raw_path,
                chunkers=[
                    MarkdownChunker(default_overlap=150, chunk_size=800),
                    PythonChunker(default_overlap=200, chunk_size=800),
                ],
                index_classes=[ChromaVectorIndex, BM25Index],
                inference_engine=llm,
                cache_path=processed_path,
                reporter_factory=TqdmReporterFactory(),
            )

            retrieved_docs_batch = engine.search(queries, k)
            generated_answers = engine.answer(queries, retrieved_docs_batch)

            file_name = os.path.basename(student_search_results_path)
            output_path = os.path.join(save_directory, file_name)

            map_dataset_answers_to_json(
                original_search_data=search_data,
                generated_answers=generated_answers,
                output_path=output_path,
            )
            print(f"Dataset de réponses sauvegardé dans {output_path}")

        except Exception as e:
            print(f"Answer dataset error : {e}", file=sys.stderr)
            sys.exit(1)

    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        try:
            print("Lancement de l'évaluation externe...")
            print(f"Fichier étudiant : {student_search_results_path}")
            print(f"Vérité terrain   : {dataset_path}")

            score = recall_evaluation(student_search_results_path, dataset_path)

            print(f"\n>>> Score Recall (IoU > 0.05) : {score:.2f}% <<<")

        except Exception as e:
            print(f"Evaluate error: {e}", file=sys.stderr)
            sys.exit(1)


def main():
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
