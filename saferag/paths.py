"""Resolve local data paths without depending on the working directory."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = PROJECT_ROOT / "local"
ADAPTIVE_RAG_ROOT = Path(
    os.environ.get("ADAPTIVE_RAG_ROOT", PROJECT_ROOT.parent / "Adaptive-RAG")
).expanduser().resolve()

LOCAL_DIRECTORIES = (
    "data/raw",
    "data/processed",
    "artifacts/embeddings",
    "artifacts/indexes",
    "models",
    "outputs/retrieval",
    "outputs/inference",
    "outputs/batches",
    "outputs/batches/metadata",
    "outputs/batches/OpenAI_Train_Batch",
    "outputs/batches/OpenAI_Train_Batch_Retrieval",
    "outputs/batches/OpenAI_Dev_Batch",
    "outputs/batches/OpenAI_Dev_Batch_Retrieval",
    "outputs/batches/Test_T",
    "outputs/annotations/Annotation_Output",
    "outputs/annotations/Annotation_Dev_Output",
    "outputs/annotations/Retrieval_Annotation_Output",
    "outputs/annotations/Retrieval_Annotation_Output_Dev",
    "archives",
    "private",
    "cache",
)


def local_path(relative_path: str) -> str:
    """Return an absolute path inside the ignored local/ directory."""
    return str(LOCAL_ROOT / relative_path)


def adaptive_rag_path(relative_path: str) -> str:
    """Return an absolute path inside the external Adaptive-RAG checkout."""
    return str(ADAPTIVE_RAG_ROOT / relative_path)


def prepare_local_directories() -> None:
    """Create output directories without downloading data or loading models."""
    for relative_path in LOCAL_DIRECTORIES:
        (LOCAL_ROOT / relative_path).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    prepare_local_directories()
    print(f"Prepared local directories: {LOCAL_ROOT}")
