# Mem0-Powered Personal Reimbursement Assistant

**HKU ECE Senior Design Project (SDP 2026–27)**  
Studying long-term memory in AI agents using open-source **Mem0 v3** (add-only storage), **Schema-Guided Memory**, custom **evidence-authority scoring**, **consolidation (`superseded` tagging)**, and **grounded abstention**, evaluated against **ATM-Bench**.

## Overview

Personal expense and reimbursement naturally produces multimodal, multi-source records (booking emails, PDF invoices, receipts). This project maps ATM-Bench's four memory puzzles onto the reimbursement domain:

1. **Personal Reference Resolution (PR)** — resolving vague references (e.g., "last Tuesday's client dinner").
2. **Conflicting Evidence Over Time** — preferring final invoices (`authority=3`) over receipts (`2`) and booking estimates (`1`) via retrieval-time reranking while keeping all original records intact (add-only audit trail).
3. **The Invisible Link** — aggregating expenses across sources via `trip_id` and `links[]`.
4. **When the Right Answer Is "I Don't Know"** — abstaining with a list of checked sources when no grounded evidence exists.

## Project Structure

```text
reimbursement-memory/
├── app/
│   └── streamlit_app.py        # Interactive demo UI + Memory Inspector + Raw-RAG comparison
├── ingest.py                   # Parses .txt/.eml/.pdf into structured 9-field JSON schema
├── memory/
│   ├── core.py                 # Mem0 add-only wrapper, SQLite side registry, consolidation, retrieval, abstention
│   └── raw_rag.py              # Raw-RAG vector-search baseline (no schema / no consolidation)
├── eval/
│   ├── queries_mini.json       # 12 hand-written queries (conflict, abstention, hidden link, lookup)
│   ├── run_eval.py             # Evaluates Proposed vs Raw-RAG (accuracy, abstention P/R, latency)
│   └── results_mini.csv        # Logged per-query evaluation results
├── data/
│   ├── mini_set/               # 5-document vertical slice + queries.json
│   └── atm_raw/                # Local ATM-Bench dataset (gitignored; do not commit)
├── docs/                       # Screenshots, backup demo video, report drafts, notes
├── setup_mini_set.py           # Generates the 5-document mini set (incl. PDF invoice)
├── smoke.py                    # Mem0 add-only smoke test (verifies ADD events & search)
└── test_phrase1.py             # End-to-end Phase 1 test (ingest -> consolidate -> query)
```

## Setup

### 1. Environment (Python 3.11)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install mem0ai==2.2.1 streamlit pdfplumber pillow python-dotenv sentence-transformers
```

### 2. API Keys
Create a `.env` file in the project root (already ignored by `.gitignore`):
```env
DEEPSEEK_API_KEY=your_deepseek_api_key
```
Embeddings run **locally** using `sentence-transformers/all-MiniLM-L6-v2` (384 dims) with local Qdrant storage, so no external embedding API key is required.

### 3. Dataset (ATM-Bench)
ATM-Bench ([https://atmbench.github.io/](https://atmbench.github.io/)) is stored **locally only** under `data/atm_raw/` (excluded from Git via `.gitignore`). Do not push raw benchmark media to GitHub.

## Quick Start

```bash
# Phase 0: Verify Mem0 add-only behaviour and mini-set ingestion
python smoke.py
python setup_mini_set.py
python ingest.py data/mini_set

# Phase 1: Ingest into Mem0 + SQLite side registry and run conflict/abstention tests
python test_phrase1.py

# Launch interactive Streamlit demo (side-by-side vs Raw-RAG baseline)
streamlit run app/streamlit_app.py

# Run 12-query mini evaluation (close Streamlit first to release Qdrant lock)
python eval/run_eval.py
```

## Preliminary Results (Phase 1 Vertical Slice)

Evaluated on the 5-document, 12-query `mini_set` (`eval/queries_mini.json`).  
*(Note: Full evaluation on the 100–150 question ATM-Bench subset is scheduled for Phase 3.)*

| Configuration | Accuracy (12) | Abstention Precision | Abstention Recall | Avg Latency |
| --- | :---: | :---: | :---: | :---: |
| Raw-RAG Baseline (`top_k=3`, no schema) | 58.3% (7/12) | 100.0% | 25.0% (1/4) | 0.78s |
| Proposed v1 (Mem0 + SQLite + `superseded`) | 66.7% (8/12) | 57.1% | 100.0% (4/4) | 0.96s |
| **Proposed v2** (+ `links[]` + raw `evidence_span` + aggregation) | **100.0% (12/12)** | **100.0%** | **100.0% (4/4)** | **0.86s** |

## Key Milestones

- **4 Jan 2027 (17:30)** — Mid-term report (20%)
- **by 22 Jan 2027** — Mid-term oral presentation
- **19 Apr 2027 (17:30)** — Final report, technical paper, and poster (80%)
