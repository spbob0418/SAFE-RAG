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

#: Control characters.
CONTROLS = {
    '\u0001', '\u0002', '\u0003', '\u0004', '\u0005', '\u0006', '\u0007', '\u0008', '\u000e', '\u000f', '\u0011',
    '\u0012', '\u0013', '\u0014', '\u0015', '\u0016', '\u0017', '\u0018', '\u0019', '\u001a', '\u001b',
}
# There are further control characters, but they are instead replaced with a space by unicode normalization
# '\u0009', '\u000a', '\u000b', '\u000c', '\u000d', '\u001c',  '\u001d', '\u001e', '\u001f'


#: Hyphen and dash characters.
HYPHENS = {
    '-',  # \u002d Hyphen-minus
    '‐',  # \u2010 Hyphen
    '‑',  # \u2011 Non-breaking hyphen
    '⁃',  # \u2043 Hyphen bullet
    '‒',  # \u2012 figure dash
    '–',  # \u2013 en dash
    '—',  # \u2014 em dash
    '―',  # \u2015 horizontal bar
}

#: Minus characters.
MINUSES = {
    '-',  # \u002d Hyphen-minus
    '−',  # \u2212 Minus
    '－',  # \uff0d Full-width Hyphen-minus
    '⁻',  # \u207b Superscript minus
}

#: Plus characters.
PLUSES = {
    '+',  # \u002b Plus
    '＋',  # \uff0b Full-width Plus
    '⁺',  # \u207a Superscript plus
}

#: Slash characters.
SLASHES = {
    '/',  # \u002f Solidus
    '⁄',  # \u2044 Fraction slash
    '∕',  # \u2215 Division slash
}

#: Tilde characters.
TILDES = {
    '~',  # \u007e Tilde
    '˜',  # \u02dc Small tilde
    '⁓',  # \u2053 Swung dash
    '∼',  # \u223c Tilde operator #in mbert vocab
    '∽',  # \u223d Reversed tilde
    '∿',  # \u223f Sine wave
    '〜',  # \u301c Wave dash #in mbert vocab
    '～',  # \uff5e Full-width tilde #in mbert vocab
}

#: Apostrophe characters.
APOSTROPHES = {
    "'",  # \u0027
    '’',  # \u2019
    '՚',  # \u055a
    'Ꞌ',  # \ua78b
    'ꞌ',  # \ua78c
    '＇',  # \uff07
}

#: Single quote characters.
SINGLE_QUOTES = {
    "'",  # \u0027
    '‘',  # \u2018
    '’',  # \u2019
    '‚',  # \u201a
    '‛',  # \u201b

}

#: Double quote characters.
DOUBLE_QUOTES = {
    '"',  # \u0022
    '“',  # \u201c
    '”',  # \u201d
    '„',  # \u201e
    '‟',  # \u201f
}

#: Accent characters.
ACCENTS = {
    '`',  # \u0060
    '´',  # \u00b4
}

#: Prime characters.
PRIMES = {
    '′',  # \u2032
    '″',  # \u2033
    '‴',  # \u2034
    '‵',  # \u2035
    '‶',  # \u2036
    '‷',  # \u2037
    '⁗',  # \u2057
}

#: Quote characters, including apostrophes, single quotes, double quotes, accents and primes.
QUOTES = APOSTROPHES | SINGLE_QUOTES | DOUBLE_QUOTES | ACCENTS | PRIMES

def normalize(text):
    for control in CONTROLS:
        text = text.replace(control, '')
    text = text.replace('\u000b', ' ').replace('\u000c', ' ').replace(u'\u0085', ' ')

    for hyphen in HYPHENS | MINUSES:
        text = text.replace(hyphen, '-')
    text = text.replace('\u00ad', '')

    for double_quote in DOUBLE_QUOTES:
        text = text.replace(double_quote, '"')  # \u0022
    for single_quote in (SINGLE_QUOTES | APOSTROPHES | ACCENTS):
        text = text.replace(single_quote, "'")  # \u0027
    text = text.replace('′', "'")     # \u2032 prime
    text = text.replace('‵', "'")     # \u2035 reversed prime
    text = text.replace('″', "''")    # \u2033 double prime
    text = text.replace('‶', "''")    # \u2036 reversed double prime
    text = text.replace('‴', "'''")   # \u2034 triple prime
    text = text.replace('‷', "'''")   # \u2037 reversed triple prime
    text = text.replace('⁗', "''''")  # \u2057 quadruple prime

    text = text.replace('…', '...').replace(' . . . ', ' ... ')  # \u2026

    for slash in SLASHES:
        text = text.replace(slash, '/')

    #for tilde in TILDES:
    #    text = text.replace(tilde, '~')

    return text


print("Loading the corpus...")
with open(PASSAGES_FILE, "r", encoding="utf8", errors='ignore') as file:
    corpus_records = json.load(file)

passages = [r["text"] for r in corpus_records]
passages_title = [r["title"] for r in corpus_records]


print("Loading FAISS index and passages...")
index_npy = np.load(DENSE_EMB_FILE)
with open(PASSAGE_IDS, "r", encoding="utf-8") as f:
    passage_ids = json.load(f)

print("Loading Contriever model...")
tokenizer = AutoTokenizer.from_pretrained(COLBERT_MODEL)
model     = AutoModel.from_pretrained(COLBERT_MODEL)
model.eval()
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

nq_train_path = adaptive_rag_path('processed_data/nq/dev.jsonl')
with open(nq_train_path, "r") as file:
    nqTrain = [json.loads(line.strip()) for line in file.readlines() if line.strip()]

queries = [item["question_text"] for item in nqTrain]

print("Lowering Queries...")
for i, query in enumerate(queries):
    queries[i] = query.lower()

print("Normalize Queries...")
for i, query in enumerate(queries):
    queries[i] = normalize(query)

def mean_pooling(token_embeddings, mask):
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
    sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
    return sentence_embeddings

def embed_queries(queries):
    """
    Embed a list of queries into ColBERT embedding space.
    Returns: numpy array of shape (len(queries), dim)
    """
    embeddings = []
    batch_size = 64
    with torch.no_grad():
        for start in tqdm(range(0, len(queries), batch_size), desc="Encoding queries"):
            if start+batch_size > len(queries)-1:
                batch_size = len(queries)-start
            batch_q = queries[start : start + batch_size]
            inputs = tokenizer(
                batch_q,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512
            ).to(device)
            output = model(**inputs)
            embedding = mean_pooling(output[0], inputs['attention_mask'])
            embeddings.append(embedding.cpu())
    all_embs = np.vstack(embeddings)
    print(f"Questions embeddings shape: {all_embs.shape}")

    return all_embs

query_embs = embed_queries(queries)
np.save(QUERY_EMBEDDING, query_embs)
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
scores, indices = index.search(query_embs, TOP_K)
print(f"Search time: {time.time()-start_time_retrieval:.1f} s.")

total = len(queries)
results = []
i = 1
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