# SafeRAG

Natural Questions와 Wikipedia passage를 이용한 검색, BGE reranking, FLAN-T5 추론 및 feedback 실험 코드입니다.

## 폴더 구성

```text
saferag/
├── saferag/                  # 재사용하는 feedback 모듈과 공통 경로 설정
│   ├── feedback_module.py
│   ├── paths.py
│   └── experimental/         # feedback_module_copy.py 실험 버전
├── scripts/
│   ├── embedding/            # BGE-M3, BM25, ColBERT, Contriever 임베딩
│   ├── indexing/             # Contriever 인덱스 생성
│   ├── retrieval/            # 검색 및 검색 결과 생성
│   ├── reranking/            # BGE-M3 reranking
│   └── archive/              # 기존 Test 버전 스크립트
├── notebooks/
│   ├── training/             # FLAN-T5 학습
│   ├── inference/            # FLAN-T5 추론 및 feedback
│   ├── evaluation/           # 평가
│   ├── preprocessing/        # 학습·추론 데이터 구성
│   └── archive/              # 기존 copy 버전 노트북
└── local/                    # Git에서 제외하는 데이터·모델·실험 결과
    ├── data/{raw,processed}/
    ├── artifacts/{embeddings,indexes}/
    ├── models/
    ├── outputs/{retrieval,inference,batches,annotations}/
    ├── archives/
    ├── private/              # API 키 문자열이 있는 비공개 노트북
    ├── backups/              # 정리 전 소스와 노트북 출력 원본
    └── cache/
```

기존 파일명은 실험 버전을 구분할 수 있도록 유지했습니다. `copy` 노트북과 일부 `Test` 스크립트는 `archive/`에서 확인할 수 있습니다. `scripts/retrieval/colbertTest.py`는 ColBERT 검색 스크립트입니다.

## 로컬 데이터

Git 저장소에는 코드와 출력이 제거된 노트북을 포함합니다. 약 406GiB의 데이터·모델·인덱스는 `local/`에 보관하며, GitHub에서 clone해도 내려받아지지 않습니다.

| 기존 위치 | 정리 후 위치 |
| --- | --- |
| `wiki.json`, `datasets/` | `local/data/raw/` |
| `Devdata.jsonl`, `qpp_train.jsonl` 등 | `local/data/processed/` |
| `*.npy`, passage ID JSON, `wikipedia_embeddings/` | `local/artifacts/embeddings/` |
| `*.index`, `bm25_wiki_with_title/` | `local/artifacts/indexes/` |
| `isUse_train/`, `flan_t5_qpp/` | `local/models/` |
| `nq_*.json` | `local/outputs/retrieval/` |
| `SafeRag*.jsonl`, `RagResult.jsonl` | `local/outputs/inference/` |
| `TrainBatch*.jsonl`, `OpenAI_*`, `Test_T/` | `local/outputs/batches/` |
| `*Annotation*` 폴더 | `local/outputs/annotations/` |
| `wikipedia_embeddings.tar` | `local/archives/` |

전체 이동 기록은 로컬의 `local/backups/before_reorganization/migration.json`에 있습니다. 정리 전 Python 파일과 노트북 원본은 같은 폴더의 `source/` 아래에 보관합니다. 기존 학습 결과와 노트북 실행 출력은 이 로컬 백업에서 확인할 수 있습니다.

새 환경에서는 필요한 데이터를 위 위치에 별도로 복원해야 합니다. 데이터 다운로드 링크와 모델 배포 주소는 아직 등록하지 않았습니다.

## 실행 방법

기존 실험 환경의 Python과 GPU 라이브러리를 사용하세요. 주요 의존성은 PyTorch, Transformers, Datasets, NumPy, pandas, tqdm, BM25S, PyStemmer, FlagEmbedding, FAISS입니다. 학습 노트북은 Evaluate 등을 추가로 사용합니다. GPU/CUDA 환경에 맞는 버전 조합을 확인해야 하며, 검증되지 않은 버전을 고정한 의존성 파일은 제공하지 않습니다.

저장소 루트에서 실행하는 예:

```bash
# 빈 출력 폴더 준비: 데이터 다운로드나 모델 로딩은 하지 않습니다.
python -m saferag.paths

# Wikipedia corpus로 BM25 인덱스 생성
python scripts/embedding/bm25Embedding.py

# Natural Questions dev 검색
python scripts/retrieval/bm25Retrieval_dev.py

# Contriever 검색 결과에 BGE reranking 적용
python scripts/reranking/bgeM3_Contriever_Dev.py
```

스크립트의 로컬 경로는 `saferag/paths.py`에서 저장소 위치를 기준으로 계산합니다. 스크립트 실행 시 필요한 출력 폴더를 준비합니다. 모델·corpus·인덱스가 없으면 해당 입력을 사용하는 단계는 실행할 수 없습니다.

일부 스크립트와 노트북은 저장소 옆의 `../Adaptive-RAG/`에서 `processed_data/nq/{train,dev}.jsonl`과 `raw_data/wiki/psgs_w100.tsv`를 읽습니다. 다른 위치를 사용하려면 실행 전에 설정하세요.

```bash
export ADAPTIVE_RAG_ROOT=/absolute/path/to/Adaptive-RAG
```

노트북은 저장소 안에서 열고 **첫 번째 경로 설정 셀부터** 실행하세요. 이 셀이 로컬 `saferag` 패키지를 import할 수 있도록 경로를 설정합니다.

```python
from saferag.feedback_module import Feedback
```

원래 실험 알고리즘과 모델 설정은 유지했으며, 정리 과정에서 전체 학습·추론을 다시 실행하지는 않았습니다.

## GitHub에 반영

```bash
git status --short
git add -A
git diff --cached --stat
git commit -m "Organize SafeRAG code, notebooks, and local artifacts"
git push origin main
```

`local/`은 `.gitignore`로 제외됩니다. API 키 문자열이 있는 `openAPI` 노트북 두 개도 `local/private/`에만 보관합니다. 공개하려면 키를 제거하고 환경변수로 바꾼 뒤 별도로 검토해야 합니다.

이번 정리는 현재 작업 파일을 정리합니다. 이전 커밋에 이미 포함된 노트북 출력은 Git 이력에 남아 있습니다.
