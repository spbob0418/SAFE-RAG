# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

# colbert_nq_retrieval.py
# Retrieve wiki passages for NaturalQuestions queries using ColBERT embeddings and FAISS

import os
import json
import numpy as np
import torch
import faiss
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import time

# --------------------
# Configuration
# --------------------
# Paths from previous embedding step
INDEX_FILE    = local_path('artifacts/indexes/wiki_colbert.index')       # FAISS index file
PASSAGE_IDS   = local_path('artifacts/embeddings/wiki_passage_ids.json')    # JSON list of passage IDs in index order
PASSAGES_FILE = local_path('data/raw/wiki.json')       # JSON list of passages in index order

# Retrieval settings
TOP_K = 50

# ColBERT model for query encoding
COLBERT_MODEL = "colbert-ir/colbertv2.0"

# --------------------
# Load FAISS index and passages
# --------------------
print("Loading FAISS index and passages...")
index = faiss.read_index(INDEX_FILE)
with open(PASSAGE_IDS, "r", encoding="utf-8") as f:
    passage_ids = json.load(f)
with open(PASSAGES_FILE, "r", encoding="utf-8") as f:
    corpus_records = json.load(f)
passages = [r["text"] for r in corpus_records]
# --------------------
# Load ColBERT tokenizer and model
# --------------------
print("Loading ColBERT model...")
tokenizer = AutoTokenizer.from_pretrained(COLBERT_MODEL)
model     = AutoModel.from_pretrained(COLBERT_MODEL)
model.eval()
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def embed_queries(queries):
    """
    Embed a list of queries into ColBERT embedding space.
    Returns: numpy array of shape (len(queries), dim)
    """
    embeddings = []
    batch_size = 16
    for i in range(0, len(queries), batch_size):
        batch_q = queries[i : i + batch_size]
        inputs = tokenizer(
            batch_q,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=64
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token representation
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls_emb)
    return np.vstack(embeddings)

# --------------------
# Load NaturalQuestions queries
# --------------------
print("Loading NaturalQuestions queries...")
# Use 'question_text' field as query
nq_train_path = adaptive_rag_path('processed_data/nq/train.jsonl')
with open(nq_train_path, "r") as file:
    nqTrain = [json.loads(line.strip()) for line in file.readlines() if line.strip()]

queries = [item["question_text"] for item in nqTrain]
queries = [queries[0]]

# --------------------
# Embed queries
# --------------------
print(f"Embedding {len(queries)} queries...")
query_embs = embed_queries(queries)

# --------------------
# Perform retrieval
# --------------------
print("Searching index for top-k passages...")
start_time_retrieval = time.time()
scores, indices = index.search(query_embs, TOP_K)  # (num_queries, TOP_K)
print(f"Search time: {time.time()-start_time_retrieval:.1f} s.")

# --------------------
# Collect and save results
# --------------------
results = []
for q, idx_list, score_list in zip(queries, indices, scores):
    hits = []
    for pid, sc in zip(idx_list, score_list):
        hits.append({
            "passage_id": passage_ids[pid],
            "passage": passages[pid],
            "score": float(sc)
        })
    results.append({
        "query": q,
        "retrieval_results": hits
    })

# Save retrieval results to JSON
output_path = local_path('outputs/retrieval/nq_colbert_retrieval.json')
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Saved retrieval results to {output_path}")
