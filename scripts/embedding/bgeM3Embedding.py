# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

# bge_m3_wiki_embedding_faiss.py
# Generate Wikipedia passage embeddings using BGE-M3 and build a FAISS index

import os
import json
import numpy as np
import faiss
import torch
from datasets import load_dataset
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm
import gc

# --------------------
# Configuration
# --------------------
MODEL_NAME      = "BAAI/bge-m3"
DATASET_NAME    = "wiki_dpr"
DATASET_CONFIG  = "psgs_w100.nq"
PASSAGES_SPLIT  = "train"

PASSAGES_FILE = local_path('data/raw/wiki.json')         # will store raw passages
PASSAGE_IDS_FILE= local_path('artifacts/embeddings/bge_m3_wiki_passage_ids.json')      # will store passage IDs
DENSE_EMB_FILE  = local_path('artifacts/embeddings/bge_m3_dense_embeddings.npy')
COLVEC_FILE     = local_path('artifacts/embeddings/bge_m3_colbert_vecs.npy')    # saved as object array
INDEX_FILE      = local_path('artifacts/indexes/bge_m3_dense.index')
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE      = 256
USE_FP16        = True  # use_fp16 for model

# --------------------
# Load model
# --------------------
model = BGEM3FlagModel(
    MODEL_NAME,
    device = DEVICE,
    use_fp16=USE_FP16
)

# --------------------
# Load wiki passages
# --------------------
print("Loading the corpus...")
with open(PASSAGES_FILE, "r", encoding="utf8", errors='ignore') as file:
    corpus_records = json.load(file)
passages = [str(r["title"]) + " " + r["text"] for r in corpus_records]
passage_ids = [r["id"] for r in corpus_records]
num_passages = len(passages)

# Save raw passages and IDs
with open(PASSAGE_IDS_FILE, "w", encoding="utf-8") as f:
    json.dump(passage_ids, f)

# --------------------
# Encode in batches
# --------------------
dense_embs = np.zeros((num_passages, 1024), dtype=np.float16)
# colbert_vecs is a list of numpy arrays: token embeddings per passage
colbert_vecs = [None] * num_passages

for start in range(0, num_passages, BATCH_SIZE):
    end = min(start + BATCH_SIZE, num_passages)
    batch = passages[start:end]
    outputs = model.encode(
        batch,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=True
    )
    # outputs['dense'][i]: dense vector
    # outputs['colbert_vecs'][i]: token-level array
    for i, d in enumerate(outputs["dense_vecs"]):
        dense_embs[start + i] = d
    for i, cv in enumerate(outputs["colbert_vecs"]):
        colbert_vecs[start + i] = cv

    torch.cuda.empty_cache()
    gc.collect()
    print(f"Embedded passages {end}/{num_passages}")

# Save embeddings
np.save(DENSE_EMB_FILE, dense_embs)
# Save colbert vectors as object array
np.save(COLVEC_FILE, np.array(colbert_vecs, dtype=object))

# --------------------
# Build FAISS index on dense embeddings
# --------------------
#dim = embeddings["dense_vecs"].shape[1]
#index = faiss.IndexFlatIP(dim)
#faiss.normalize_L2(embeddings["dense_vecs"])
#index.add(embeddings["dense_vecs"])
#faiss.write_index(index, INDEX_FILE)

#print(f"Indexed {num_passages} passages into {INDEX_FILE}")

