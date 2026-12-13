# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

from pathlib import Path
import numpy as np
import bm25s
import Stemmer
from tqdm import tqdm
import json


def main(index_dir=local_path('artifacts/indexes/bm25_wiki_with_title'), mmap=True):
    if mmap:
        print("Using memory-mapped index (mmap) to reduce memory usage.")

    timer = bm25s.utils.benchmark.Timer("[BM25S]")

    nq_train_path = adaptive_rag_path('processed_data/nq/train.jsonl')
    with open(nq_train_path, "r") as file:
        nqTrain = [json.loads(line.strip()) for line in file.readlines() if line.strip()]
    queries_lst = [item["question_text"] for item in nqTrain]
    print(f"Loaded {len(queries_lst)} queries.")

    stemmer = Stemmer.Stemmer("english")
    
    # Tokenize the queries
    queries_tokenized = bm25s.tokenize(queries_lst, stemmer=stemmer, return_ids=False)
    
    # # Alternatively, you can use the following code to tokenize the queries
    # # using the saved tokenizer from the index directory
    # tokenizer = bm25s.tokenization.Tokenizer(stemmer=stemmer)
    # tokenizer.load_stopwords(index_dir)
    # tokenizer.load_vocab(index_dir)
    # queries_tokenized = tokenizer.tokenize(queries_lst, update_vocab=False)

    mem_use = bm25s.utils.benchmark.get_max_memory_usage()
    print(f"Initial memory usage: {mem_use:.2f} GB")

    # Load the BM25 index and retrieve the top-k results
    print(f"Loading the BM25 index for: wiki")
    t = timer.start("Loading index")
    topK=50
    retriever = bm25s.BM25.load(index_dir, mmap=mmap, load_corpus=True)
    num_docs = retriever.scores['num_docs']
    timer.stop(t, show=True, n_total=num_docs)

    mem_use = bm25s.utils.benchmark.get_max_memory_usage()
    print(f"Memory usage after loading the index: {mem_use:.2f} GB")

    print("Retrieving the top-k results...")
    t = timer.start("Retrieving")
    results = retriever.retrieve(queries_tokenized, k=topK)
    timer.stop(t, show=True, n_total=len(queries_lst))

    # get memory usage
    mem_use = bm25s.utils.benchmark.get_max_memory_usage()
    print(f"Final (peak) memory usage: {mem_use:.2f} GB")

    #print("-" * 50)
    #first_result = results.documents[0]
    #print(f"First score (# 1 result): {results.scores[0, 0]:.4f}")
    #print(f"First result (# 1 result):\n{first_result[0]}")
    #print(results)
    finalResult = []
    for i, result in enumerate(results.documents):
        hits = []
        for j in range(topK):
            hits.append({
                "passage_id": result[j]['id'],
                "title": result[j]['title'],
                "passage": result[j]['text'],
                "score": float(results.scores[i,j])
            })
        finalResult.append({
            "query": queries_lst[i],
            "retrieval_result": hits
        })
    output_path = local_path('outputs/retrieval/nq_bm25_retrieval.json')
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(finalResult, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(mmap=True)