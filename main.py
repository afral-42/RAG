from os import path

from chunking.md_chunker import MarkdownChunker
from chunking.processor import ChunkingProcessor
from chunking.py_chunker import PythonChunker
from indexing.bm25 import BM25Index


def main() -> None:
    chunking_proc = ChunkingProcessor([
        MarkdownChunker("vllm-0.10.1", 100, 2000),
        PythonChunker("vllm-0.10.1", 100, 2000)
    ])
    index = BM25Index(chunking_proc, "data/processed")
    index.index()
    index.search(
        query="What are the default values for FP8_MIN and FP8_MAX constants in vLLM's triton_flash_attention module?",
        k=10
    )

if __name__ == "__main__":
    main()
