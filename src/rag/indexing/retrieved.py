"""Batch of chunks returned by one index."""

from dataclasses import dataclass

import numpy


@dataclass
class RetrievedChunks:
    """Ranked passages for a batch of queries.

    Attributes:
        scores: Score of each passage, shaped like ``docs``.
        docs: Passage text, one row per query.
        metadatas: Metadata of each passage, aligned with ``docs``.
    """

    scores: numpy.ndarray
    docs: numpy.ndarray
    metadatas: numpy.ndarray
