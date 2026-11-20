from tqdm import tqdm

from rag.reporters.factory import ReporterFactory
from rag.reporters.task import TaskReporter


class TqdmTaskReporter(TaskReporter):
    def __init__(self, total: int, desc: str) -> None:
        super().__init__(total=total, desc=desc)
        self._bar = tqdm(total=total, desc=desc)

    def process(self, n: int = 1) -> None:
        self._bar.update(n)

    def close(self) -> None:
        self._bar.close()


class TqdmReporterFactory(ReporterFactory):
    def create_chunk_task(self, total: int) -> TaskReporter:
        return TqdmTaskReporter(total=total, desc="Chunking")

    def create_index_task(self, total: int, name: str) -> TaskReporter:
        return TqdmTaskReporter(total=total, desc=f"Indexing {name}")

    def create_inference_task(self, total: int) -> TaskReporter:
        return TqdmTaskReporter(total=total, desc="Inference")
