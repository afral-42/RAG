"""Local recall@k scored against an answered dataset."""

from pathlib import Path

import numpy as np

from rag.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def extract_results(
    student_results_path: str, dataset_path: str
) -> tuple[StudentSearchResults, RagDataset]:
    """Load a search file and the ground-truth dataset.

    Args:
        student_results_path: JSON written by ``search_dataset``.
        dataset_path: Answered dataset used as ground truth.

    Returns:
        The parsed student results and the reference dataset.

    Raises:
        FileNotFoundError: One of the two paths is missing.
    """
    if not Path(student_results_path).exists():
        raise FileNotFoundError(f"{student_results_path} doesn't exist")
    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"{dataset_path} doesn't exist")

    with (
        open(student_results_path, "r", encoding="utf-8") as student_res,
        open(dataset_path, "r", encoding="utf-8") as dataset_res,
    ):
        results = StudentSearchResults.model_validate_json(
            student_res.read()
        )
        dataset = RagDataset.model_validate_json(dataset_res.read())

        return (results, dataset)


def map_queries(
    answers: list[MinimalSearchResults],
) -> dict[str, list[MinimalSource]]:
    """Index retrieved passages by question id.

    Args:
        answers: Search rows to index.

    Returns:
        Mapping from ``question_id`` to its retrieved passages.
    """
    return {
        answer.question_id: answer.retrieved_sources for answer in answers
    }


def _in(a: MinimalSource, b: MinimalSource) -> bool:
    """Tell whether two spans overlap enough to count as a hit.

    Args:
        a: Span returned by retrieval.
        b: Ground-truth span.

    Returns:
        True when both spans share a file and their IoU is at least 0.05.
    """
    if a.file_path != b.file_path:
        return False

    intersection = max(
        min(a.last_character_index, b.last_character_index)
        - max(a.first_character_index, b.first_character_index),
        0,
    )
    union = (
        (a.last_character_index - a.first_character_index)
        + (b.last_character_index - b.first_character_index)
        - intersection
    )
    if union <= 0:
        return False

    return (intersection / union) >= 0.05


def compute_sources_score(
    dataset_sources: list[MinimalSource],
    result_sources: list[MinimalSource],
) -> float:
    """Compute the fraction of reference spans found in the results.

    Args:
        dataset_sources: Ground-truth spans for one question.
        result_sources: Spans retrieved for that question.

    Returns:
        Recall for this question, between 0 and 1.
    """
    if not dataset_sources:
        return 0.0

    found_count = sum(
        1
        for expected in dataset_sources
        if any(_in(result, expected) for result in result_sources)
    )

    return found_count / len(dataset_sources)


def recall_evaluation(student_results_path: str, dataset_path: str) -> float:
    """Average per-question recall of a search file.

    Args:
        student_results_path: JSON written by ``search_dataset``.
        dataset_path: Answered dataset used as ground truth.

    Returns:
        Mean recall over answered questions, as a percentage.
    """
    results, dataset = extract_results(student_results_path, dataset_path)
    queries_map = map_queries(results.search_results)

    stats = []

    for truth_q in dataset.rag_questions:
        if not isinstance(truth_q, AnsweredQuestion):
            continue

        dataset_sources = truth_q.sources
        result_sources = queries_map.get(truth_q.question_id, [])

        if not result_sources:
            stats.append(0.0)
        else:
            stats.append(
                compute_sources_score(dataset_sources, result_sources)
            )

    return float(np.mean(stats) * 100) if stats else 0.0
