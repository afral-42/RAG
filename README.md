*This project has been created as part of the 42 curriculum by abounoua.*

# RAG Against the Machine

A modular, CPU-friendly Retrieval-Augmented Generation (RAG) pipeline built in Python to index a large codebase (`vLLM`), retrieve exact source locations, generate grounded answers with a local LLM (`Qwen/Qwen3-0.6B`), and evaluate retrieval quality using `Recall@k`.


## Description

Large Language Models have static knowledge cutoffs and cannot reliably answer questions about private or fast-evolving codebases. **RAG Against the Machine** solves this by decoupling knowledge storage from generation:

1. **Ingestion & Indexing:** Scans Python (`.py`), Markdown (`.md`), and PDF (`.pdf`, bonus via PyMuPDF) files, splits them into language-aware chunks while preserving exact character offsets, and builds persistent lexical and semantic indexes.
2. **Hybrid Retrieval:** Combines sparse keyword search (`BM25`) and dense semantic search (`ChromaDB` + `BAAI/bge-small-en-v1.5`) using Reciprocal Rank Fusion (`RRF`) to return the top-k source spans.
3. **Incremental Indexing & Batching:** Tracks file modification times (`mtime`) to re-index only added, modified, or deleted files, and processes embeddings, queries, and LLM generation in batches for high throughput on CPU.
4. **Grounded Generation & Serving:** Injects retrieved snippets into a structured prompt to generate faithful answers locally using `Qwen/Qwen3-0.6B`, exposed via both a Python Fire CLI and a local FastAPI HTTP server.


## System Architecture

The application follows a decoupled, interface-driven architecture (`BaseChunker`, `BaseIndex`, `ReporterFactory`) orchestrated by `RAGEngine`:

```mermaid
flowchart TD
Entry["CLI (Python Fire) / FastAPI (/search, /answer)"] --> Engine["RAGEngine"]

subgraph Indexing ["Indexing Pipeline (Incremental)"]
    State["state.py (mtime diff)"] --> Chunkers["Chunkers (Markdown / Python / PDF)"]
    Chunkers --> BuildBM25["BM25Index (path + camel/snake split)"]
    Chunkers --> BuildChroma["ChromaVectorIndex (bge-small, cosine, batch 512)"]
    BuildBM25 --> Storage[("data/processed/ (Persisted Indexes)")]
    BuildChroma --> Storage
end

subgraph Retrieval ["Hybrid Retrieval Pipeline (Batched)"]
    Query["Query Batch"] --> SearchBM25["BM25Index.search()"]
    Query --> SearchChroma["ChromaVectorIndex.search() (+ BGE prefix)"]
    SearchBM25 --> RRF["RRFRankingBatch (k=60, weights 1.0 / 1.0)"]
    SearchChroma --> RRF
    RRF --> TopK["Top-k Source Spans (StudentSearchResults)"]
end

subgraph Generation ["Answer Generation Pipeline"]
    TopK --> Prompt["Context Prompt Builder"]
    Prompt --> LLM["InferenceEngine (Qwen/Qwen3-0.6B, batch=3)"]
    LLM --> Output["Grounded Answer (StudentSearchResultsAndAnswer)"]
end

Engine --> State
Engine --> Query
Storage -.-> SearchBM25
Storage -.-> SearchChroma
```

### Key Components

* **`src/rag/chunking/`**: Language-specific chunkers (`MarkdownChunker`, `PythonChunker`, and `PdfChunker` based on PyMuPDF) inheriting from `BaseChunker`.
* **`src/rag/indexing/`**:
* `BM25Index`: Sparse lexical index powered by `bm25s` with code-aware preprocessing.
* `ChromaVectorIndex`: Dense vector index powered by `ChromaDB` and `sentence-transformers`.
* `RRFRankingBatch`: Weighted Reciprocal Rank Fusion merger operating on query batches.
* `state.py`: Tracks file modification timestamps (`index_state.json`) to enable incremental updates.


* **`src/rag/inference.py`**: Batched local LLM inference wrapper for `Qwen/Qwen3-0.6B` with left-padding and `enable_thinking=False`.
* **`src/rag/models.py` & `mappers.py**`: Strict Pydantic models (`MinimalSource`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) and JSON serializers.
* **`src/rag/reporters/`**: Progress reporting abstraction (`TqdmReporterFactory`) decoupled from core engine logic.
* **`src/rag/api.py`**: Local FastAPI server exposing `/search` and `/answer` endpoints.


## Chunking Strategy

Code, documentation, and PDFs have different structural boundaries, so dedicated chunking strategies are implemented using LangChain's `RecursiveCharacterTextSplitter`:

* **Markdown (`.md`)**: Uses `Language.MARKDOWN` separators (headers, paragraphs, code fences) to preserve semantic sections.
* **Python (`.py`)**: Uses `Language.PYTHON` separators (classes, functions, blocks) to avoid cutting functions mid-definition.
* **PDF (`.pdf` — Bonus)**: Implemented in `PdfChunker` using `PyMuPDFLoader` (backed by **PyMuPDF / `fitz**`) for fast, accurate text extraction from PDF documents, followed by recursive character splitting with configurable size and overlap.
* **Configuration & Offset Preservation**:
* Default `max_chunk_size`: **2000 characters** (strictly enforced to comply with the evaluation `max_context_length` limit).
* Every chunk is generated with `add_start_index=True` and assigned a unique `chunk_id` (UUID).
* Original `page_content` is never mutated, guaranteeing that `first_character_index` and `last_character_index` (`start_index + len(page_content)`) match the raw corpus verbatim.




## Retrieval Method & Mathematical Foundations

A single retrieval method struggles on mixed code/documentation repositories: lexical search misses paraphrased questions, while dense embeddings can miss exact API names or file paths. This project combines three stages:

### 1. Enriched BM25 (`bm25s`)

Before tokenization, each chunk is temporarily transformed with **file path breadcrumbs** (splitting `/`, `.`, `_`, `-` into searchable tokens) and **identifier splitting** (`camelCase` and `snake_case` expansion), while keeping the original tokens and removing English stopwords (`stopwords="en"`). The original `page_content` remains untouched in the stored corpus.

For a query $Q = \{q_1, \dots, q_n\}$ and a document chunk $D$, the Okapi BM25 relevance score is computed as:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{\vert{}D\vert{}}{\text{avgdl}}\right)}$$

where:

* $f(q_i, D)$ is the term frequency of $q_i$ in chunk $D$,
* $\vert{}D\vert{}$ is the length of chunk $D$ and $\text{avgdl}$ is the average chunk length in the corpus,
* $k_1$ controls term-frequency saturation (preventing a single repeated keyword from dominating the score),
* $b$ controls document length normalization,
* $\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$ weights rare terms higher than common ones ($N$ is the total number of chunks and $n(q_i)$ is the number of chunks containing $q_i$).

### 2. Dense Semantic Search (`ChromaDB` + `BAAI/bge-small-en-v1.5`)

* Uses `BAAI/bge-small-en-v1.5` (33M parameters, fast on CPU) with `normalize_embeddings=True` and **cosine similarity** (`hnsw:space: cosine`):

$$\text{sim}(u, v) = \frac{u \cdot v}{\Vert{}u\Vert{} \, \Vert{}v\Vert{}}$$

* **Path-aware embeddings**: Vectors are computed on `File: {source}\n{page_content}` while storing the unmodified `page_content` in ChromaDB so character offsets remain exact.
* **Query prefixing**: At search time, queries are prefixed with the model's official instruction (`"Represent this sentence for searching relevant passages: "`).

### 3. Reciprocal Rank Fusion (`RRFRankingBatch`)

Both retrievers run independently in batch mode, and their ranked lists are fused without requiring score calibration across incompatible scales:

$$\text{RRF}(d) = \sum_{m \in \{\text{Chroma}, \text{BM25}\}} \frac{w_m}{k + \text{rank}_m(d)}$$

with rank constant $k = 60$ and balanced weights $w_{\text{Chroma}} = 1.0$, $w_{\text{BM25}} = 1.0$.


## Incremental Indexing & Batching

### Incremental Indexing (`state.py`)

To avoid rebuilding the entire index (~4 minutes) whenever a file changes, `get_files_to_index()` compares current file modification timestamps (`mtime`) against a persisted manifest (`data/processed/index_state.json`):

* **Added or modified files**: Only the affected files are re-chunked. Existing chunks for those paths are removed and replaced in `ChromaVectorIndex` (via `collection.delete(where={"source": {"$in": updated_files}})`) and `BM25Index`.
* **Deleted files**: Stale paths present in `index_state.json` but missing on disk are automatically purged from both indexes.
* Once both indexes are updated, `save_index_state()` persists the new state.

### End-to-End Batching Strategy

To meet strict CPU latency constraints, operations are batched across all three stages of the pipeline:

* **Vector Indexing**: `ChromaVectorIndex._add_chunks()` encodes and inserts documents in batches of **512 chunks** (`batch_size = 512`), balancing RAM usage and embedding throughput while updating `tqdm` progress bars incrementally.
* **Batch Retrieval**: `RAGEngine.search()`, `BM25Index.search()`, `ChromaVectorIndex.search()`, and `RRFRankingBatch.fuse()` all operate on `list[str]` query batches natively, allowing 100–200 dataset questions to be vectorized and retrieved in a single pass.
* **Batched LLM Inference**: `InferenceEngine.generate()` processes prompts in batches (`batch_size = 3`) using `tokenizer.padding_side = "left"` (required for decoder-only causal LMs like `Qwen/Qwen3-0.6B`) and `enable_thinking=False` to keep generation fast and concise.


## Performance Analysis

All evaluations were run on a **CPU-only 42 campus machine** over the full **mixed index (`all` — `.py` and `.md` combined)**, without any category filtering or Cross-Encoder reranking, using the official evaluation script (`IoU > 0.05`, `max_context_length = 2000`).

### Final Results vs. Subject Thresholds

| Metric | Subject Requirement | Achieved Result | Status |
| --- | --- | --- | --- |
| **Docs — Recall@5** | >= 80.0% | **87.0%** *(R@1: 58.0%, R@3: 75.0%, R@10: 89.0%)* | Pass (+7.0 pts) |
| **Code — Recall@5** | >= 50.0% | **76.8%** *(R@1: 46.5%, R@3: 69.7%, R@10: 82.8%)* | Pass (+26.8 pts) |
| **Full Indexing Time** | <= 5 min | **~4 min 19 s** *(14,952 chunks)* | Pass |
| **Search Throughput (200 q.)** | <= 90 s | **~73 s** *(36.4 s for 99 code questions)* | Pass |
| **JSON Schema Validity** | `True` | **`True`** | Pass |

### Optimization Progression (Recall@5)

| Iteration | Docs Recall@5 | Code Recall@5 | Key Change |
| --- | --- | --- | --- |
| Baseline (MiniLM + raw BM25) | 81.0% | 52.5% | Initial hybrid setup |
| + `bge-small` + Enriched BM25 | 85.0% | 66.7% | Path breadcrumbs, `camelCase`/`snake_case` split, stopwords |
| + Path in Chroma + Cosine + Prefix | **87.0%** | **74.7%** | Full `bge-small` spec + path-aware dense embeddings |
| + Chunk/Overlap Tuning | **87.0%** | **76.8%** | Reduced index time from 5m41s to **4m19s** while boosting Code R@5 |


## Design Decisions

* **No Category Filtering Hack**: Retrieval always runs on the unified index (`all`) by default rather than filtering by file extension based on dataset filenames. This ensures genuine generalization on unseen or mixed private datasets.
* **No Cross-Encoder Reranker**: While a Cross-Encoder can improve top-k precision, it adds significant CPU latency during batch search. Optimizing both first-stage retrievers (BM25 + `bge-small`) achieved 87.0% / 76.8% Recall@5 well within the 90-second search budget.
* **Separation of Indexed Text vs. Stored Content**: Injecting file paths and split identifiers into temporary indexing strings—without altering `doc.page_content`—boosted Code Recall@5 by over 20 points while keeping character spans 100% valid.
* **Local HTTP API**: Implemented with FastAPI and a `lifespan` context manager to load the persisted indexes and `Qwen/Qwen3-0.6B` once at startup.


## Challenges Faced

1. **Staying Under the 5-Minute CPU Indexing Limit**: Switching from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5` initially pushed full indexing to 5m41s (over the 5-minute cap). Tuning chunk sizes and overlap reduced the total chunk count from ~29,000 to ~14,952, bringing cold indexing down to **4m19s** while improving Code Recall@5 to 76.8%.
2. **Code Identifier Matching**: Natural-language questions rarely match raw `snake_case` or `camelCase` symbols verbatim. Adding identifier splitting and file path breadcrumbs to BM25, plus `File: {source}` prefixes to dense embeddings, bridged this gap without corrupting source offsets.
3. **RRF Weight Tuning**: Over-weighting BM25 (`1.9` vs `1.0`) improved Code Recall@1 (+5 pts) but hurt Recall@5 (-6 pts) by suppressing strong semantic matches from `bge-small`. Balanced weights (`[1.0, 1.0]`) delivered the highest overall Recall@5.
4. **Disk Space Constraints**: Installing PyTorch, Hugging Face models, and `uv` caches quickly filled the 42 home directory quota. Cleaning `~/.cache/uv` and keeping heavy artifacts out of Git resolved this.


## Instructions

### Prerequisites

* Python 3.10+
* `uv` package manager
* Internet access for initial dependency and Hugging Face model downloads (`BAAI/bge-small-en-v1.5`, `Qwen/Qwen3-0.6B`)

### Installation

``` bash
make install

# Equivalent to:

uv sync
```

### Makefile Rules

| Command | Description |
| --- | --- |
| `make install` | Install dependencies via `uv sync` |
| `make run` | Run the main CLI entry point |
| `make debug` | Run the CLI with Python's built-in `pdb` debugger |
| `make clean` | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache`, and build artifacts |
| `make lint` | Run `flake8` and `mypy` with all mandatory flags |


## Example Usage

All CLI commands are built with Python Fire and invoked via `uv run python -m src <command>`:

### 1. Index the Corpus

``` bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Search a Single Query

``` bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

### 3. Search a Dataset

``` bash
uv run python -m src search_dataset 

--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json 

--k 10 

--save_directory data/output/search_results/UnansweredQuestions
```

### 4. Generate an Answer for a Single Query

``` bash
uv run python -m src answer "What is PagedAttention?" --k 5
```

### 5. Generate Answers for a Dataset

``` bash
uv run python -m src answer_dataset 

--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json 

--save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 6. Evaluate Retrieval Locally

``` bash
uv run python -m src evaluate 

--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json 

--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### 7. Launch the Local HTTP API (Bonus)

``` bash
uv run python -m src api
```

Once running on `http://127.0.0.1:8000`, interactive Swagger documentation is available at `/docs`, with `POST /search` and `POST /answer` endpoints:

``` bash
curl -X POST http://127.0.0.1:8000/search 

-H "Content-Type: application/json" 

-d '{"query": "How does PagedAttention work?", "k": 5}'
```


## Resources

### Technical References

* [BAAI/bge-small-en-v1.5 — Hugging Face Model Card](https://huggingface.co/BAAI/bge-small-en-v1.5)
* [Qwen/Qwen3-0.6B — Hugging Face Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
* [bm25s — Fast BM25 in Python](https://github.com/xhluca/bm25s)
* [ChromaDB Documentation](https://docs.trychroma.com/)
* [Reciprocal Rank Fusion (Cormack et al., 2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
* [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)
* [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)
* [Pydantic v2 Documentation](https://docs.pydantic.dev/)
* [FastAPI Documentation](https://fastapi.tiangolo.com/)

### AI Usage

AI assistance was used during development as a technical thought partner for:

* Diagnosing retrieval bottlenecks (BM25 tokenization, `bge-small` cosine distance and query prefixing, RRF weight trade-offs).
* Brainstorming architecture decisions (comparing Cross-Encoders vs. first-stage retrieval optimization, preserving character offsets during text enrichment).
* Code review for edge cases, static typing (`mypy`), and structuring this `README.md`.

All code, experiments, and benchmarks were implemented, tested, and verified locally on the target datasets.