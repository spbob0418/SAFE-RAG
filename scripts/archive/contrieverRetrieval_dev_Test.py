# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

import os
import json
import numpy as np
import torch
import faiss
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import pandas as pd
from tqdm import tqdm
import time

INDEX_FILE    = local_path('artifacts/indexes/contriever_passage.index')       # FAISS index file
PASSAGE_IDS   = local_path('artifacts/embeddings/contriever_ids.json')    # JSON list of passage IDs in index order
PASSAGES_FILE = local_path('data/raw/wiki.json')
COLBERT_MODEL = "facebook/contriever"
QUERY_EMBEDDING = local_path('artifacts/embeddings/contriever_query_embeding_dev.npy')
DENSE_EMB_FILE  = local_path('artifacts/embeddings/contriever_embeddings.npy')

TOP_K = 50

print("Loading the corpus...")
with open(PASSAGES_FILE, "r", encoding="utf8", errors='ignore') as file:
    corpus_records = json.load(file)

passages = [r["text"] for r in corpus_records]
passages_title = [r["title"] for r in corpus_records]


print("Loading FAISS index and passages...")
index_npy = np.load(DENSE_EMB_FILE)
with open(PASSAGE_IDS, "r", encoding="utf-8") as f:
    passage_ids = json.load(f)

print("Loading Dev Data...")
nq_dev_path = adaptive_rag_path('processed_data/nq/dev.jsonl')
with open(nq_dev_path, "r") as file:
    nqTrain = [json.loads(line.strip()) for line in file.readlines() if line.strip()]

queries = [item["question_text"] for item in nqTrain]

query_embs = np.load(QUERY_EMBEDDING)
print("Building Index")
dim = index_npy.shape[1]
res = faiss.StandardGpuResources()
index = faiss.IndexFlatIP(dim)
gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
print(gpu_index.is_trained)
allembeddings = index_npy.astype('float32')
gpu_index.add(allembeddings)
print(gpu_index.ntotal)
print("Start Indexing...")
start_time_retrieval = time.time()
scores, indices = gpu_index.search(query_embs, TOP_K)
print(f"Search time: {time.time()-start_time_retrieval:.1f} s.")

total = len(queries)
results = []
i = 1
print(f"Passage_ids len:{len(passage_ids)}")
for q, idx_list, score_list in zip(queries, indices, scores):
    hits = []
    for pid, sc in zip(idx_list, score_list):
        hits.append({
            "passage_id": passage_ids[pid],
            "title": passages_title[pid],
            "passage": passages[pid],
            "score": float(sc)
        })
    results.append({
        "query": q,
        "retrieval_results": hits
    })
    print(f"Retrieval Finished {i}/{len(queries)} queriess")
    i+=1


output_path = local_path('outputs/retrieval/nq_contriever_retrieval_dev.json')
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Saved retrieval results to {output_path}")