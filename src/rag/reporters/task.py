class TaskReporter:
    def __init__(self, total: int, desc: str) -> None:
        self.total = total
        self.desc = desc

    def process(self, n: int = 1) -> None:
        pass

    def close(self) -> None:
        pass
