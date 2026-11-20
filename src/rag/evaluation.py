from pathlib import Path

import numpy as np

from rag.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSource,
    RagDataset,
    StudentSearchResultsAndAnswer,
)


def extract_results(
    student_results_path: str, dataset_path: str
) -> tuple[StudentSearchResultsAndAnswer, RagDataset]:
    if not Path(student_results_path).exists():
        raise FileNotFoundError(f"{student_results_path} doesn't exist")
    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"{dataset_path} doesn't exist")

    with (
        open(student_results_path, "r", encoding="utf-8") as student_res,
        open(dataset_path, "r", encoding="utf-8") as dataset_res,
    ):
        results = StudentSearchResultsAndAnswer.model_validate_json(student_res.read())
        dataset = RagDataset.model_validate_json(dataset_res.read())

        return (results, dataset)


def map_queries(answers: list[MinimalAnswer]) -> dict[str, list[MinimalSource]]:
    return {answer.question_id: answer.retrieved_sources for answer in answers}


def _in(a: MinimalSource, b: MinimalSource) -> bool:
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

    return (intersection / union) >= 0.05


def compute_sources_score(
    dataset_sources: list[MinimalSource], result_sources: list[MinimalSource]
) -> float:
    if not dataset_sources:
        return 0.0

    found_count = sum(
        1
        for expected in dataset_sources
        if any(_in(result, expected) for result in result_sources)
    )

    return found_count / len(dataset_sources)


def recall_evaluation(student_results_path: str, dataset_path: str) -> float:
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
            stats.append(compute_sources_score(dataset_sources, result_sources))

    return float(np.mean(stats) * 100) if stats else 0.0
