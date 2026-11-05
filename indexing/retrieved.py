from dataclasses import dataclass

import numpy


@dataclass
class RetrievedChunks:
    scores: numpy.ndarray
    docs: numpy.ndarray
    metadatas: numpy.ndarray
