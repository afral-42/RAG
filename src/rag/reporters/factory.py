from rag.reporters.task import TaskReporter


class ReporterFactory:
    def create_chunk_task(self, total: int) -> TaskReporter:
        return TaskReporter(total=total, desc="Chunking")

    def create_index_task(self, total: int, name: str) -> TaskReporter:
        return TaskReporter(total=total, desc=f"Indexing {name}")

    def create_inference_task(self, total: int) -> TaskReporter:
        return TaskReporter(total=total, desc="Inference")
