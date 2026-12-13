# SafeRAG

Experimental code for retrieval, BGE reranking, FLAN-T5 inference, and feedback using Natural Questions and Wikipedia passages.

## Directory Structure

```text
saferag/
├── saferag/                  # Reusable feedback modules and shared path configuration
│   ├── feedback_module.py
│   ├── paths.py
│   └── experimental/         # Experimental feedback_module_copy.py implementation
├── scripts/
│   ├── embedding/            # BGE-M3, BM25, ColBERT, and Contriever embeddings
│   ├── indexing/             # Contriever index construction
│   ├── retrieval/            # Retrieval and retrieval result generation
│   ├── reranking/            # BGE-M3 reranking
│   └── archive/              # Earlier Test scripts
├── notebooks/
│   ├── training/             # FLAN-T5 training
│   ├── inference/            # FLAN-T5 inference and feedback
│   ├── evaluation/           # Evaluation
│   ├── preprocessing/        # Training and inference data preparation
│   └── archive/              # Earlier copy notebooks
└── local/                    # Data, models, and experiment outputs excluded from Git
    ├── data/{raw,processed}/
    ├── artifacts/{embeddings,indexes}/
    ├── models/
    ├── outputs/{retrieval,inference,batches,annotations}/
    ├── archives/
    ├── private/              # Private notebooks containing API key strings
    ├── backups/              # Original source files and notebook outputs before reorganization
    └── cache/
```

Original filenames have been preserved to distinguish experiment variants. Notebooks with `copy` in their names and some `Test` scripts are stored in `archive/`. The `scripts/retrieval/colbertTest.py` file is the ColBERT retrieval script.

## Local Data

The Git repository is intended to contain code and notebooks with their outputs cleared. Approximately 406 GiB of data, models, and indexes are stored locally under `local/` and are not downloaded when cloning the repository from GitHub.

| Original Location | Location After Reorganization |
| --- | --- |
| `wiki.json`, `datasets/` | `local/data/raw/` |
| `Devdata.jsonl`, `qpp_train.jsonl`, etc. | `local/data/processed/` |
| `*.npy`, passage ID JSON files, `wikipedia_embeddings/` | `local/artifacts/embeddings/` |
| `*.index`, `bm25_wiki_with_title/` | `local/artifacts/indexes/` |
| `isUse_train/`, `flan_t5_qpp/` | `local/models/` |
| `nq_*.json` | `local/outputs/retrieval/` |
| `SafeRag*.jsonl`, `RagResult.jsonl` | `local/outputs/inference/` |
| `TrainBatch*.jsonl`, `OpenAI_*`, `Test_T/` | `local/outputs/batches/` |
| `*Annotation*` directories | `local/outputs/annotations/` |
| `wikipedia_embeddings.tar` | `local/archives/` |

The complete migration log is stored locally at `local/backups/before_reorganization/migration.json`. Original Python files and notebooks from before the reorganization are kept in the `source/` subdirectory of the same backup folder. Previous training results and notebook execution outputs are available in this local backup.

When setting up a new environment, restore the required data separately to the locations listed above. Data download links and model distribution URLs have not yet been provided.

## Running the Experiments

Use the Python and GPU libraries from the original experiment environment. The main dependencies are PyTorch, Transformers, Datasets, NumPy, pandas, tqdm, BM25S, PyStemmer, FlagEmbedding, and FAISS. Training notebooks also use Evaluate and additional libraries. Check version compatibility with your GPU and CUDA environment; no dependency file with unverified pinned versions is provided.

Run the following commands from the repository root:

```bash
# Create empty output directories without downloading data or loading models.
python -m saferag.paths

# Build a BM25 index from the Wikipedia corpus.
python scripts/embedding/bm25Embedding.py

# Retrieve passages for the Natural Questions development set.
python scripts/retrieval/bm25Retrieval_dev.py

# Apply BGE reranking to Contriever retrieval results.
python scripts/reranking/bgeM3_Contriever_Dev.py
```

Local paths are resolved relative to the repository location by `saferag/paths.py`. Scripts create the output directories they need when run. Steps that require models, a corpus, or indexes cannot run until those inputs are available.

Some scripts and notebooks read `processed_data/nq/{train,dev}.jsonl` and `raw_data/wiki/psgs_w100.tsv` from a neighboring `../Adaptive-RAG/` directory. To use a different location, set the following environment variable before running them:

```bash
export ADAPTIVE_RAG_ROOT=/absolute/path/to/Adaptive-RAG
```

Open notebooks from within the repository and **run the first path setup cell before any other cells**. This cell configures the import path for the local `saferag` package.

```python
from saferag.feedback_module import Feedback
```

The original experimental algorithms and model settings have been preserved. Full training and inference were not rerun during the reorganization.

## Pushing Changes to GitHub

```bash
git status --short
git add -A
git diff --cached --stat
git commit -m "Organize SafeRAG code, notebooks, and local artifacts"
git push origin main
```

The `local/` directory is excluded by `.gitignore`. Two `openAPI` notebooks containing API key strings are also kept only in `local/private/`. Before publishing them, remove the keys, replace them with environment variables, and review the notebooks separately.

The reorganization applies to the current working files. Notebook outputs already included in earlier commits remain in the original repository's Git history.
