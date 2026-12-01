"""Build progress reporters for each pipeline stage."""

from rag.reporters.task import TaskReporter


class ReporterFactory:
    """Create silent reporters. Subclasses can render them instead."""

    def create_chunk_task(self, total: int) -> TaskReporter:
        """Create the reporter used while files are split.

        Args:
            total: Number of files that will be chunked.

        Returns:
            Reporter for the chunking stage.
        """
        return TaskReporter(total=total, desc="Chunking")

    def create_index_task(self, total: int, name: str) -> TaskReporter:
        """Create the reporter used while an index is built.

        Args:
            total: Number of chunks that will be indexed.
            name: Index implementation being filled.

        Returns:
            Reporter for the indexing stage.
        """
        return TaskReporter(total=total, desc=f"Indexing {name}")

    def create_inference_task(self, total: int) -> TaskReporter:
        """Create the reporter used while answers are generated.

        Args:
            total: Number of prompts that will be decoded.

        Returns:
            Reporter for the generation stage.
        """
        return TaskReporter(total=total, desc="Inference")
