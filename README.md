# NeuralAbstract

A hybrid semantic search engine over **150,000+ arXiv AI/ML abstracts**. It combines keyword search (BM25) with dense vector search (FAISS) using Reciprocal Rank Fusion (RRF), paired with a React UI for side-by-side comparison and a full evaluation suite to measure what actually works.

## Key Highlights

* Built a hybrid semantic search engine over **150,000+ arXiv AI/ML abstracts** combining BM25 and FAISS (`BAAI/bge-small-en-v1.5`) via Reciprocal Rank Fusion (`k = 60`), boosting **NDCG@5 by +11.3%** (`0.773 → 0.861`, **95% CI `[+0.025, +0.154]`**) overall, **Precision@5 from `0.750 → 0.875`**, and **Conceptual NDCG@5 by +32.0%** (`0.546 → 0.721`) at **35.3 ms** average query latency across an 815-judgment evaluation suite.
* Benchmarked MiniLM (`all-MiniLM-L6-v2`) against BGE (`bge-small-en-v1.5`) embeddings and showed that fusing a weak dense retriever into RRF can actively degrade ranking quality (`Hybrid MiniLM` dropped **-9.2%** below BM25 on conceptual `NDCG@10`), using empirical evaluation to guide model selection.
* Developed a FastAPI backend and React + Tailwind UI featuring side-by-side retrieval comparison, overlap analysis, human relevance labeling, and a dedicated benchmark dashboard.

## What It Does

Standard keyword search breaks when you describe a concept instead of naming the paper (e.g., *"making large models run on phones"* instead of *"quantization"*). Pure vector search often misses exact technical acronyms like *LoRA* or *FlashAttention*.

NeuralAbstract runs both and merges the rankings so you get:

* **BM25** for exact technical terms and acronyms
* **FAISS Dense Search** (MiniLM & BGE embeddings) for conceptual and natural-language queries
* **Hybrid RRF** to fuse both ranked lists without needing score normalization
* **Compare & Benchmark UI** to inspect overlap between retrieval modes and track evaluation metrics

### Interface Preview

<img src="docs/screenshots/compare-mode.png" alt="Side-by-Side Compare Mode" width="650" />

*Side-by-side comparison of Hybrid RRF and BM25 results with overlap analysis.*

<img src="docs/screenshots/benchmark-tab.png" alt="Benchmark Dashboard" width="650" />

*Built-in evaluation dashboard tracking NDCG@K, Recall@K, and query latency.*

## Dataset & Pipeline

1. **Data Sources & Ingestion (`ingest.py`, `ingest_kaggle.py`):** Ingests **150,000 AI/ML paper abstracts** (`cs.AI`, `cs.LG`, `cs.CL`, 2018–2026) from the Kaggle arXiv snapshot or live arXiv API, storing structured metadata in SQLite (`papers.db`).
2. **Indexing (`build_index.py`, `embeddings.py`):** Builds a `bm25s` lexical index alongside FAISS dense vector indexes for both MiniLM and BGE embeddings.
3. **Retrieval (`search_engine.py`):** Executes BM25, dense, or Hybrid RRF queries over the indexes.
4. **API & Frontend (`main.py`, `src/App.jsx`):** FastAPI backend serving search, comparison, labeling, and benchmark endpoints to a React + Tailwind interface.
5. **Evaluation (`benchmark_runner.py`, `evaluate.py`, `labels.json`):** Runs a 16-query, 815-judgment ground-truth benchmark to measure Precision@K, NDCG@K, Recall@K, bootstrap 95% confidence intervals, and query latency across all retrieval modes.

## Evaluation Setup & Architecture Specs

* **Dense Models:** `BAAI/bge-small-en-v1.5` (384-dim, query-prefixed) and `sentence-transformers/all-MiniLM-L6-v2` (384-dim).
* **Vector Index:** `faiss.IndexIDMap(faiss.IndexFlatIP)` over L2-normalized `float32` vectors (exact cosine similarity).
* **Hybrid Fusion:** Reciprocal Rank Fusion (`k = 60`) over top-50 dense and top-50 sparse candidates.
* **Labeling Protocol:** 16 queries, 815 binary (`0/1`) self-judged relevance labels pooled from top-20 candidates across BM25, Dense, and Hybrid systems (`pool_builder.py`, `labels_store.py`).
* **Hardware & Latency Scope:** Measured on a 13th Gen Intel Core i7-13620H laptop CPU (no GPU); reported latency **includes query embedding generation** plus index retrieval.

## Benchmark Results

Evaluated on **16 queries** (8 plain-English conceptual queries + 8 exact ML terms) with **815 labeled relevance judgments**:

| Method | Precision@5 | NDCG@5 | NDCG@10 | Recall@5 | Recall@10 | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (Baseline) | 0.750 | 0.773 | 0.771 | 0.121 | 0.261 | 3.2 ms |
| Dense (MiniLM) | 0.713 | 0.728 | 0.720 | 0.109 | 0.206 | 32.4 ms |
| Hybrid RRF (MiniLM) | 0.763 | 0.789 | 0.740 | 0.118 | 0.214 | 24.3 ms |
| Dense (BGE) | 0.800 | 0.820 | 0.780 | 0.125 | 0.218 | 33.9 ms |
| **Hybrid RRF (BGE)** | **0.875** | **0.861** | **0.811** | **0.161** | **0.266** | **35.3 ms** |

* **95% Bootstrap CI (`Hybrid RRF (BGE)` vs `BM25`, 1,000 resamples):**
  * **NDCG@5:** mean diff `+0.0873`, 95% CI **`[+0.0248, +0.1544]`** (`W/T/L = 5/9/2`)
  * **NDCG@10:** mean diff `+0.0398`, 95% CI **`[-0.0322, +0.1140]`** (`W/T/L = 6/5/5`)

### Breakdown by Query Type (Conceptual vs. Exact-Term)

| Query Type | Method | Precision@5 | NDCG@5 | NDCG@10 | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Conceptual (8 queries)** | BM25 (Baseline) | 0.500 | 0.546 | 0.568 | Struggles when exact terms are absent |
| **Conceptual (8 queries)** | Hybrid RRF (MiniLM) | 0.525 | 0.578 | 0.516 | **Drops -9.2% below BM25 at @10** |
| **Conceptual (8 queries)** | **Hybrid RRF (BGE)** | **0.750** | **0.721 (+32.0%)** | **0.664 (+17.0%)** | Largest semantic gain |
| **Exact-Term (8 queries)** | BM25 (Baseline) | 1.000 | 1.000 | 0.974 | Ceiling lexical matching |
| **Exact-Term (8 queries)** | Hybrid RRF (MiniLM) | 1.000 | 1.000 | 0.964 | Matches BM25 at @5 |
| **Exact-Term (8 queries)** | Hybrid RRF (BGE) | 1.000 | 1.000 | 0.957 | Matches BM25 at @5 |

**Key takeaways:**

* **Hybrid RRF (BGE)** beats BM25 by **+11.3% on NDCG@5** overall (`0.773 → 0.861`) and **+32.0% on conceptual NDCG@5** (`0.546 → 0.721`), while raising **Precision@5** from `0.750` to `0.875`. *(Note: Recall@5 is naturally capped at ~0.147 on average because queries average ~33.9 relevant papers each, making NDCG@5 and Precision@5 cleaner headline metrics.)*
* **Fusing a weak dense retriever can hurt:** `Hybrid RRF (MiniLM)` underperformed BM25 at @10 (`0.740` vs `0.771` overall; `0.516` vs `0.568` on conceptual queries), proving that RRF only beats lexical search when the dense model is strong enough for domain-specific technical text.
* On exact-term queries (*LoRA*, *RLHF*, *Mamba*), hybrid matches BM25 at `@5`; on conceptual queries (*"reducing hallucinations in chatbots"*), it significantly outperforms it.

## Tech Stack

* **Backend:** Python, FastAPI, SQLite
* **Search & Embeddings:** FAISS, BM25 (`bm25s`), Sentence-Transformers (MiniLM, BGE)
* **Frontend:** React, Vite, Tailwind CSS

## Quick Start

```bash
# 1. Install backend & frontend dependencies
pip install -r requirements.txt
npm install

# 2. Ingest papers (choose live arXiv API sample or Kaggle snapshot) and build indexes
python ingest.py          # or: python ingest_kaggle.py
python build_index.py

# 3. Launch both FastAPI (127.0.0.1:8000) and Vite UI (localhost:5174)
python run.py
```

To re-run the benchmark suite and tests:

```bash
pytest tests/
python evaluate.py --save benchmark_results.json
```

## Limitations & Next Steps

* **Sample Size & Pooling Bias:** The current evaluation set contains 16 self-judged queries (815 graded judgments) pooled from the tested systems; while bootstrap confidence intervals are reported, expanding to 30+ queries with blind/external labeling is needed for tighter statistical power.
* **Cross-Encoder Reranking:** Adding a lightweight cross-encoder (e.g., `ms-marco-MiniLM-L-6-v2`) to rerank the top-20 Hybrid RRF candidates is the natural next step to push conceptual NDCG@5 further.
* **Downstream Integration:** This hybrid retrieval engine is designed to serve as the core retrieval layer for an upcoming **Agentic RAG** workflow.
