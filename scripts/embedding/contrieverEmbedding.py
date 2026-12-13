# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

# contriever_wiki_embedding_faiss.py
# Generate wiki passage embeddings using Contriever and build a FAISS index

import os
import json
import numpy as np
import torch
import faiss
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

# --------------------
# Configuration
# --------------------
MODEL_NAME   = "facebook/contriever"

PASSAGES_FILE = local_path('data/raw/wiki.json')         # JSON list of passages in index order
PASSAGE_IDS   = local_path('artifacts/embeddings/contriever_wiki_passage_ids.json')      # JSON list of passage IDs
EMB_FILE      = local_path('artifacts/embeddings/contriever_passage_embs.npy')  # (N, dim)
INDEX_FILE    = local_path('artifacts/indexes/contriever_passage.index')

BATCH_SIZE   = 128
MAX_LENGTH   = 512
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------
# Mean Pooling Function
# --------------------
def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).bool()
    token_embeddings = token_embeddings.masked_fill(~mask, 0.0)
    summed = token_embeddings.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts

# --------------------
# Main Script
# --------------------
def main():
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME).to("cuda:0")

    n_gpus = 2
    if n_gpus > 1:
        print(f"🚀 Wrapping model with DataParallel on {n_gpus} GPUs")
        model = torch.nn.DataParallel(model)

    model.eval()

    # Load wiki passages (DPR format)
    print("Loading the corpus...")
    with open(PASSAGES_FILE, "r", encoding="utf8", errors='ignore') as file:
        corpus_records = json.load(file)

    passages = [str(r["title"]) + " " + r["text"] for r in corpus_records]
    passage_ids = [r["id"] for r in corpus_records]

    # Embed passages in batches
    all_embs = []
    for i in range(0, len(passages), BATCH_SIZE):
        batch_texts = passages[i : i + BATCH_SIZE]
        inputs = tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)
            embs = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
            all_embs.append(embs.cpu().numpy())

        print(f"Embedded {min(i+BATCH_SIZE, len(passages))}/{len(passages)} passages")

    all_embs = np.vstack(all_embs)
    np.save(EMB_FILE, all_embs)
    print(f"Saved passage embeddings to {EMB_FILE}")
    with open(PASSAGE_IDS, "w", encoding="utf-8") as f:
        json.dump(passage_ids, f)

    # Build FAISS index (inner product)
    dim = all_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(all_embs)
    index.add(all_embs)
    faiss.write_index(index, INDEX_FILE)
    print(f"Indexed {all_embs.shape[0]} passages into {INDEX_FILE}")

if __name__ == "__main__":
    main()
