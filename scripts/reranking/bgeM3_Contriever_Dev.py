# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

# bge_m3_embedding_with_colbert_memmap.py
# Memory-efficient extraction of both dense and ColBERT-style token embeddings using BGE-M3,
# saving both to single memmap .npy files.

import os
import json
import numpy as np
import torch
import gc
from datasets import load_dataset
from FlagEmbedding import FlagReranker
from tqdm import tqdm

# --------------------
# Configuration
# --------------------
MODEL_NAME           = 'BAAI/bge-reranker-v2-m3'

RETRIEVAL_RESULT     = local_path('outputs/retrieval/nq_contriever_retrieval_dev.json')
PASSAGE_IDS_FILE     = local_path('artifacts/embeddings/bge_m3_passage_ids.json')
USE_FP16             = True

# --------------------
# Setup
# --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------
# Load model
# --------------------
model = FlagReranker(MODEL_NAME, use_fp16=True)

# --------------------
# Load passages
# --------------------
print("Loading the retrieval result...")
with open(RETRIEVAL_RESULT, "r", encoding="utf8", errors='ignore') as file:
    retrieval_result = json.load(file)
print("Reranking...")
results=[]
for start in tqdm(range(0, len(retrieval_result)), desc="Reranking"):
    queries = retrieval_result[start]
    query = queries["query"]
    retrieval = queries["retrieval_results"]
    rerankCandidate = []
    for r in retrieval:
        rerankCandidate.append([query,r["passage"]])
    scores = model.compute_score(rerankCandidate, normalize=True)
    rerankingResult = []
    for i, r in enumerate(retrieval):
        rerankingResult.append((scores[i],r))
    rerankingResult.sort(key=lambda x: x[0], reverse=True)
    result = []
    for r in rerankingResult:
        r[1]["score"] = r[0]
        result.append(r[1])
    results.append({
        "query": query,
        "retrieval_results": result
    })
output_path = local_path('outputs/retrieval/nq_bge_reranking_dev.json')
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Saved reranking results to {output_path}")
    