# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

import pickle
import glob
import numpy as np
import json
import faiss

DENSE_EMB_FILE  = local_path('artifacts/embeddings/contriever_embeddings.npy')
PASSAGE_IDS_FILE      = local_path('artifacts/embeddings/contriever_ids.json')
INDEX_FILE    = local_path('artifacts/indexes/contriever_passage.index')

file_path = local_path('artifacts/embeddings/wikipedia_embeddings/*')
input_paths = glob.glob(file_path)

input_paths = sorted(input_paths)

allid = []
allembeddings = np.array([])
for i, file_paths in enumerate(input_paths):
    print(f"Loading file {file_paths}")
    with open(file_paths, "rb") as fin:
        ids, embeddings = pickle.load(fin)
    allid.extend(ids)
    allembeddings = np.vstack((allembeddings, embeddings)) if allembeddings.size else embeddings



with open(PASSAGE_IDS_FILE, "w", encoding="utf-8") as f:
    json.dump(allid, f)

np.save(DENSE_EMB_FILE, allembeddings)

dim = allembeddings.shape[1]
res = faiss.StandardGpuResources()
index = faiss.IndexFlatIP(dim)
gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
print(gpu_index.is_trained)
allembeddings = allembeddings.astype('float32')
gpu_index.add(allembeddings)
print(gpu_index.ntotal)
faiss.write_index(gpu_index, INDEX_FILE)
print(f"Indexed {allembeddings.shape[0]} passages into {INDEX_FILE}")