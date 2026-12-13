# Resolve project paths when this script is launched from any directory.
from pathlib import Path as _ProjectPath
import sys as _sys

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from saferag.paths import local_path, adaptive_rag_path, prepare_local_directories

prepare_local_directories()

from pathlib import Path
import bm25s
import Stemmer
import json
import os
import pandas as pd

def make_index(input_filepath, output_index_dir):
    print("Loading the corpus...")
    with open(input_filepath, "r", encoding="utf8", errors='ignore') as file:
        corpus_records = json.load(file)
    

    print("Preparing corpus...")
    corpus_lst = [str(r["title"]) + " " + r["text"] for r in corpus_records]
    stemmer = Stemmer.Stemmer("english")
    print("Start Indexing...")
    tokenizer = bm25s.tokenization.Tokenizer(stemmer=stemmer)
    corpus_tokens = tokenizer.tokenize(corpus_lst, return_as="tuple")
    retriever = bm25s.BM25(corpus=corpus_records)
    retriever.index(corpus_tokens)

    print("Saving results...")
    retriever.save(output_index_dir, corpus = corpus_records)
    tokenizer.save_vocab(output_index_dir)
    tokenizer.save_stopwords(output_index_dir)
    print(f"Saved the index to {output_index_dir}.")

    # get memory usage
    mem_use = bm25s.utils.benchmark.get_max_memory_usage()
    print(f"Peak memory usage: {mem_use:.2f} GB")

if __name__=="__main__":
    filepath = local_path('data/raw/wiki.json')
    output_index_dir = local_path('artifacts/indexes/bm25_wiki_with_title')

    make_index(filepath, output_index_dir)
    print("indexing done!")
