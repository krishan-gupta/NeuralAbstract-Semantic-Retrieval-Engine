# NeuralAbstract

A hybrid semantic search engine over **150,000+ arXiv AI/ML abstracts**. It combines keyword search (BM25) with dense vector search (FAISS) using Reciprocal Rank Fusion (RRF), paired with a React UI for side-by-side comparison and a full evaluation suite to measure what actually works.

## Key Highlights

* Built a hybrid semantic search engine over **150,000+ arXiv AI/ML abstracts** combining BM25 and FAISS (BGE embeddings) via Reciprocal Rank Fusion, boosting **Recall@5 by 32.5%** and **NDCG@5 by 11.3%** over a BM25 baseline (**66.4 ms** avg latency) across an 815-judgment evaluation suite.
* Engineered an end-to-end retrieval evaluation pipeline (16 queries, 815 labeled judgments) benchmarking BM25, dense FAISS, and Hybrid RRF; achieved **+32.5% Recall@5** over BM25 and **+29.1% Recall@5** over dense-only BGE with **0.861 NDCG@5**.
* Benchmarked MiniLM against BGE embeddings to diagnose why lightweight dense models trailed BM25 on technical jargon, using empirical evaluation to guide model selection.
* Developed a FastAPI backend and React + Tailwind UI featuring side-by-side retrieval comparison, overlap analysis, and a dedicated benchmark dashboard.

## What It Does

Standard keyword search breaks when you describe a concept instead of naming the paper (e.g., *"making large models run on phones"* instead of *"quantization"*). Pure vector search often misses exact technical acronyms like *LoRA* or *FlashAttention*.

NeuralAbstract runs both and merges the rankings so you get:

* **BM25** for exact technical terms and acronyms
* **FAISS Dense Search** (MiniLM & BGE embeddings) for conceptual and natural-language queries
* **Hybrid RRF** to fuse both ranked lists without needing score normalization
* **Compare & Benchmark UI** to inspect overlap between retrieval modes and track evaluation metrics

## Dataset & Pipeline

1. **Data Sources & Ingestion (`ingest.py`, `ingest_kaggle.py`):** Ingests **150,000+ AI/ML paper abstracts** (including titles, authors, categories, and publication dates) from the Kaggle arXiv dataset and live arXiv API, storing structured metadata in SQLite.
2. **Indexing (`build_index.py`, `embeddings.py`):** Builds a BM25 lexical index alongside FAISS dense vector indexes for both local (MiniLM) and BGE embeddings.
3. **Retrieval (`search_engine.py`):** Executes BM25, dense, or Hybrid RRF queries over the indexes.
4. **API & Frontend (`main.py`, `src/App.jsx`):** FastAPI backend serving search, comparison, and benchmark endpoints to a React + Tailwind interface.
5. **Evaluation (`benchmark_runner.py`, `evaluate.py`, `labels.json`):** Runs a 16-query, 815-judgment ground-truth benchmark to measure Recall@K, NDCG@K, and query latency across all retrieval modes.

## Benchmark Results

Evaluated on **16 queries** (a mix of plain-English conceptual queries and exact ML terms) with **815 labeled relevance judgments**:

| Method | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 (Baseline) | 0.121 | 0.261 | 0.773 | 0.771 | 5.5 ms |
| Dense (MiniLM) | 0.109 | 0.206 | 0.728 | 0.720 | 54.6 ms |
| Hybrid RRF (MiniLM) | 0.118 | 0.214 | 0.789 | 0.740 | 60.6 ms |
| Dense (BGE) | 0.125 | 0.218 | 0.820 | 0.780 | 65.3 ms |
| **Hybrid RRF (BGE)** | **0.161** | **0.266** | **0.861** | **0.811** | **66.4 ms** |

**Key takeaways:**

* **Hybrid RRF (BGE)** beats BM25 by **+32.5% on Recall@5** and **+11.3% on NDCG@5** (and beats dense-only BGE by **+29.1% on Recall@5**).
* Local MiniLM embeddings underperformed BM25 on technical jargon, which is why BGE was added and benchmarked.
* On exact-term queries (*LoRA*, *RLHF*, *Mamba*), hybrid matches BM25; on conceptual queries (*"reducing hallucinations in chatbots"*), it significantly outperforms it.

## Tech Stack

* **Backend:** Python, FastAPI, SQLite
* **Search & Embeddings:** FAISS, BM25, Sentence-Transformers (MiniLM, BGE)
* **Frontend:** React, Vite, Tailwind CSS

## Quick Start

```bash
# Backend
pip install -r requirements.txt
python build_index.py
python run.py

# Frontend
npm install
npm run dev
```

To re-run the benchmark suite:

```bash
python benchmark_runner.py
```
