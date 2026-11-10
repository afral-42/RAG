from transformers import AutoModelForCausalLM, AutoTokenizer

from chunking.md_chunker import MarkdownChunker
from chunking.py_chunker import PythonChunker
from indexing.bm25 import BM25Index
from indexing.vector import ChromaVectorIndex
from inference import InferenceEngine
from rag import RAGEngine
from reporters import TqdmReporterFactory


def main() -> None:
    path_to_codebase = "vllm-0.10.1"
    cache_dir = "data/processed"

    print("1. Chargement du modèle d'inférence (Qwen)...")
    model_id = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    llm = InferenceEngine(tokenizer=tokenizer, model=model)

    print("2. Initialisation du moteur RAG (Chunking/Indexing lazy)...")
    engine = RAGEngine.from_path(
        path=path_to_codebase,
        chunkers=[
            MarkdownChunker(default_overlap=150, chunk_size=800),
            PythonChunker(default_overlap=200, chunk_size=800),
        ],
        index_classes=[ChromaVectorIndex, BM25Index],
        inference_engine=llm,
        cache_path=cache_dir,
        reporter_factory=TqdmReporterFactory(),
    )
    print("Moteur RAG prêt !\n")

    test_queries = [
        "What are the default values for FP8_MIN and FP8_MAX constants in vLLM's triton_flash_attention module?",
        "How is the KV cache memory allocated and managed?",
        "What is the purpose of the BlockSpaceManager?",
    ]
    k = 5

    print(
        f"3. Recherche + génération (Batch de {len(test_queries)} questions)...\n"
    )

    retrieved = engine.search(test_queries, k=k)
    answers = engine.answer(test_queries, retrieved)

    for i, (query, answer) in enumerate(zip(test_queries, answers), 1):
        print(f"{'=' * 80}")
        print(f"Requête {i} : {query}")
        print(f"{'-' * 80}")
        print(f"Réponse :\n{answer}\n")


if __name__ == "__main__":
    main()
