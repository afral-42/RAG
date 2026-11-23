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


def map_search_results_to_display(results: list[Document]) -> str:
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
    sources = []
    for doc in results:
        sources.append(
            MinimalSource(
                file_path=doc.metadata["source"],
                first_character_index=doc.metadata["start_index"],
                last_character_index=doc.metadata["start_index"]
                + len(doc.page_content),
            )
        )

    search_result = MinimalSearchResults(
        question_id=str(uuid.uuid4()), question=query, retrieved_sources=sources
    )

    final_output = StudentSearchResults(search_results=[search_result], k=k)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_dataset_search_results_to_json(
    dataset_questions: list[dict[str, Any]],
    k: int,
    all_results: list[list[Document]],
    output_path: str,
) -> None:
    all_search_results = []

    for question_item, results in zip(dataset_questions, all_results):
        sources = []
        for doc in results:
            sources.append(
                MinimalSource(
                    file_path=doc.metadata["source"],
                    first_character_index=doc.metadata["start_index"],
                    last_character_index=doc.metadata["start_index"]
                    + len(doc.page_content),
                )
            )

        search_result = MinimalSearchResults(
            question_id=question_item["question_id"],
            question=question_item["question"],
            retrieved_sources=sources,
        )

        all_search_results.append(search_result)

    final_output = StudentSearchResults(search_results=all_search_results, k=k)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_answer_result_to_json(
    query: str,
    k: int,
    results: list,
    answer: str,
    output_path: str,
) -> None:
    sources = []
    for doc in results:
        sources.append(
            MinimalSource(
                file_path=doc.metadata["source"],
                first_character_index=doc.metadata["start_index"],
                last_character_index=doc.metadata["start_index"]
                + len(doc.page_content),
            )
        )

    answer_result = MinimalAnswer(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
        answer=answer,
    )

    final_output = StudentSearchResultsAndAnswer(search_results=[answer_result], k=k)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))


def map_dataset_answers_to_json(
    original_search_data: dict, generated_answers: list[str], output_path: str
) -> None:
    search_results_data = original_search_data.get("search_results", [])
    k = original_search_data.get("k", 5)

    minimal_answers = []

    for result_dict, answer_text in zip(search_results_data, generated_answers):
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

    final_output = StudentSearchResultsAndAnswer(search_results=minimal_answers, k=k)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))
