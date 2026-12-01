"""Command-line entry point for ``python -m src``."""

import fire

from rag.cli import RagCLI


def main() -> None:
    """Expose the RAG commands through Python Fire."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
