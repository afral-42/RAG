"""Serialize retrieved passages into the subject JSON models."""

import uuid
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from rag.models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def _source_from_document(doc: Document) -> MinimalSource:
    """Convert one chunk into a character span.

    Args:
        doc: Chunk whose metadata holds ``source`` and ``start_index``.

    Returns:
        Span covering ``doc`` inside its source file.
    """
    start = doc.metadata["start_index"]
    return MinimalSource(
        file_path=doc.metadata["source"],
        first_character_index=start,
        last_character_index=start + len(doc.page_content),
    )


def map_search_results_to_display(results: list[Document]) -> str:
    """Format passages for a terminal.

    Args:
        results: Passages to display, best first.

    Returns:
        A readable block with the path, offset, and text of each passage.
    """
    return "\n\n".join(
        f"Result {index} - {doc.metadata.get('source', 'Unknown source')}"
        f" (start: {doc.metadata.get('start_index', 'unknown')})\n"
        f"{doc.page_content}"
        for index, doc in enumerate(results, start=1)
    )


def map_search_result_to_json(
    query: str,
    k: int,
    results: list[Document],
    output_path: str,
) -> None:
    """Write one question's passages as ``StudentSearchResults``.

    Args:
        query: Question that was searched.
        k: Number of passages that were requested.
        results: Passages to store.
        output_path: JSON file to create or replace.
    """
    sources = [_source_from_document(doc) for doc in results]

    search_result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
    )

    final_output = StudentSearchResults(
        search_results=[search_result],
        k=k,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_dataset_search_results_to_json(
    dataset_questions: list[dict[str, Any]],
    k: int,
    all_results: list[list[Document]],
    output_path: str,
) -> None:
    """Write a dataset search as ``StudentSearchResults``.

    Args:
        dataset_questions: Input rows, each with an id and a question.
        k: Number of passages requested per question.
        all_results: Passages aligned with ``dataset_questions``.
        output_path: JSON file to create or replace.
    """
    all_search_results = []

    for question_item, results in zip(dataset_questions, all_results):
        sources = [_source_from_document(doc) for doc in results]

        search_result = MinimalSearchResults(
            question_id=question_item["question_id"],
            question=question_item["question"],
            retrieved_sources=sources,
        )

        all_search_results.append(search_result)

    final_output = StudentSearchResults(
        search_results=all_search_results,
        k=k,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_answer_result_to_json(
    query: str,
    k: int,
    results: list[Document],
    answer: str,
    output_path: str,
) -> None:
    """Write one answered question as ``StudentSearchResultsAndAnswer``.

    Args:
        query: Question that was answered.
        k: Number of passages that were requested.
        results: Passages cited in the output.
        answer: Generated answer.
        output_path: JSON file to create or replace.
    """
    sources = [_source_from_document(doc) for doc in results]

    answer_result = MinimalAnswer(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
        answer=answer,
    )

    final_output = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_dataset_answers_to_json(
    original_search_data: dict[str, Any],
    generated_answers: list[str],
    output_path: str,
) -> None:
    """Attach answers to the passages of an existing search file.

    Args:
        original_search_data: Parsed ``StudentSearchResults`` document.
        generated_answers: Answers aligned with ``search_results``.
        output_path: JSON file to create or replace.
    """
    search_results_data = original_search_data.get("search_results", [])
    k = original_search_data.get("k", 5)

    minimal_answers = []

    pairs = zip(search_results_data, generated_answers)
    for result_dict, answer_text in pairs:
        sources = []
        for src in result_dict.get("retrieved_sources", []):
            sources.append(
                MinimalSource(
                    file_path=src["file_path"],
                    first_character_index=src["first_character_index"],
                    last_character_index=src["last_character_index"],
                )
            )

        minimal_answer = MinimalAnswer(
            question_id=result_dict["question_id"],
            question=result_dict["question"],
            retrieved_sources=sources,
            answer=answer_text,
        )
        minimal_answers.append(minimal_answer)

    final_output = StudentSearchResultsAndAnswer(
        search_results=minimal_answers,
        k=k,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))
