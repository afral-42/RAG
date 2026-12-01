"""Progress hook with no visible output."""


class TaskReporter:
    """Count processed items without rendering a progress bar."""

    def __init__(self, total: int, desc: str) -> None:
        """Remember the expected total and the task label.

        Args:
            total: Number of items the task is expected to process.
            desc: Short label of the task.
        """
        self.total = total
        self.desc = desc

    def process(self, n: int = 1) -> None:
        """Record that ``n`` more items were processed.

        Args:
            n: Number of items finished since the previous call.
        """

    def close(self) -> None:
        """Release resources held by the reporter."""
