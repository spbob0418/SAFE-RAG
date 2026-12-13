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
import pandas as pd
from transformers import AutoTokenizer, AutoModel


MODEL_NAME     = "colbert-ir/colbertv2.0"
BATCH_SIZE     = 32
MAX_LENGTH     = 256
INDEX_FILE     = local_path('artifacts/indexes/wiki_colbert.index')
EMB_FILE       = local_path('artifacts/embeddings/wiki_colbert_embeddings.npy')
PASSAGE_IDS    = local_path('artifacts/embeddings/wiki_passage_ids.json')

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModel.from_pretrained(MODEL_NAME)
model.eval()
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

wikipath = adaptive_rag_path('raw_data/wiki/psgs_w100.tsv')
wikiDF = pd.read_csv(wikipath, sep='\t')

passages = wikiDF["text"]
passage_ids = wikiDF["id"]

unique_map = {}
unique_passages = []
unique_ids = []
for pid, text in zip(passage_ids, passages):
    if text not in unique_map:
        unique_map[text] = pid
        unique_passages.append(text)
        unique_ids.append(pid)
passages = unique_passages
passage_ids = unique_ids

def embed_batch(texts):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        # Use [CLS] token representation
        embs = outputs.last_hidden_state[:,0,:].cpu().numpy()
    return embs

if not os.path.exists(EMB_FILE):
    all_embs = []
    for start in range(0, len(passages), BATCH_SIZE):
        batch_texts = passages[start:start+BATCH_SIZE]
        embs = embed_batch(batch_texts)
        all_embs.append(embs)
        print(f"Embedded passages {start}-{start+len(batch_texts)}/{len(passages)}")
    all_embs = np.vstack(all_embs)
    np.save(EMB_FILE, all_embs)
    # Save passage IDs with same order
    with open(PASSAGE_IDS, "w") as f:
        json.dump(passage_ids, f)
else:
    all_embs = np.load(EMB_FILE)
    with open(PASSAGE_IDS, "r") as f:
        passage_ids = json.load(f)

d = all_embs.shape[1]
index = faiss.IndexFlatIP(d)   # inner product similarity
index.add(all_embs)
faiss.write_index(index, INDEX_FILE)
print(f"Indexed {all_embs.shape[0]} passages -> {INDEX_FILE}")