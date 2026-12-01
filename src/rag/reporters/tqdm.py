"""Progress reporters that render a tqdm bar."""

from tqdm import tqdm

from rag.reporters.factory import ReporterFactory
from rag.reporters.task import TaskReporter


class TqdmTaskReporter(TaskReporter):
    """Task reporter that advances a tqdm progress bar."""

    def __init__(self, total: int, desc: str) -> None:
        """Open a progress bar for ``total`` items.

        Args:
            total: Number of items the bar expects.
            desc: Label shown beside the bar.
        """
        super().__init__(total=total, desc=desc)
        self._bar = tqdm(total=total, desc=desc)

    def process(self, n: int = 1) -> None:
        """Advance the bar by ``n`` items.

        Args:
            n: Number of items finished since the previous call.
        """
        self._bar.update(n)

    def close(self) -> None:
        """Close the progress bar."""
        self._bar.close()


class TqdmReporterFactory(ReporterFactory):
    """Factory that creates tqdm-backed reporters."""

    def create_chunk_task(self, total: int) -> TaskReporter:
        """Create a visible reporter for file chunking.

        Args:
            total: Number of files that will be chunked.

        Returns:
            Reporter for the chunking stage.
        """
        return TqdmTaskReporter(total=total, desc="Chunking")

    def create_index_task(self, total: int, name: str) -> TaskReporter:
        """Create a visible reporter for index construction.

        Args:
            total: Number of chunks that will be indexed.
            name: Index implementation being filled.

        Returns:
            Reporter for the indexing stage.
        """
        return TqdmTaskReporter(total=total, desc=f"Indexing {name}")

    def create_inference_task(self, total: int) -> TaskReporter:
        """Create a visible reporter for answer generation.

        Args:
            total: Number of prompts that will be decoded.

        Returns:
            Reporter for the generation stage.
        """
        return TqdmTaskReporter(total=total, desc="Inference")
