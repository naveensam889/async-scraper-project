# Research Notes (Step 5)

## Embedding Model
- **Current choice:** `BAAI/bge-small-en-v1.5` (normalized embeddings) for ingestion and vector lookup in `pgvector`.
- **Why it fits Step 5 notes:** Hugging Face LLM Course (Ch. 1) and Karpathy/3Blue1Brown framing separate encoder-style representation from autoregressive generation; no LLM answer step is wired up yet.

## Context Limits
- **Chunking constraint:** Split with the embedding model's native tokenizer (`add_special_tokens=False`, 400-token target) to avoid silent truncation and keep chunks focused.
- **Open limit:** End-to-end prompt/context-window budgeting for the future LLM step is not set yet.

## Planned Evaluation Metrics (Not Yet Measured — Outside Step 5 Scope)
None of the metrics below were taught in the Step 5 materials (Hugging Face Ch. 1, 3Blue1Brown, Karpathy, Made With ML); they are placeholder IR/RAG targets to learn and measure later once retrieval and generation exist:
- **Retrieval (to learn/measure later):** Recall@k, MRR, and hybrid/reranker lift once retrieval queries exist.
- **Generation (future):** Groundedness/citation accuracy and hallucination rate on a small test set.
- **Systems:** End-to-end p95 latency and ingestion throughput.