# AuditQwen RAG Starter

A minimal, local-first RAG application for connecting the AuditQwen model to enterprise documents. It implements the code layer discussed for the project:

1. Document ingestion (PDF, TXT, Markdown)
2. Text normalization and overlapping chunking
3. Sentence-Transformers embeddings
4. Persistent Chroma vector index
5. Top-k similarity retrieval
6. AuditQwen generation through Ollama's local `/api/chat` endpoint
7. Strict ANSWER / ABSTAIN / CONFLICT response validation
8. Retrieval evaluation (Recall@K, Precision@K, MRR) and status classification metrics
9. Direct Streamlit integration and unit tests

This is a reproducible **baseline scaffold**, not a claim that retrieval quality or end-to-end RAG performance has already been validated.

## Architecture

```text
PDF / TXT / MD
     |
     v
Extraction + normalization
     |
     v
Character-window chunking ---- metadata + stable chunk IDs
     |
     v
Sentence-Transformers embeddings
     |
     v
Chroma persistent vector store
     |
Question --> embedding --> top-k retrieval
                              |
                              v
                   Query-local context IDs [C1], [C2], ...
                              |
                              v
                     AuditQwen via Ollama
                              |
                              v
              JSON parser + schema + citation-ID validation
                              |
                              v
                 ANSWER / ABSTAIN / CONFLICT
```

## 1. Requirements

- Python 3.10 or 3.11 recommended
- Ollama installed and running locally
- Your AuditQwen model imported/pulled into Ollama
- Internet access for the first install/model download only

## 2. Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `AUDITQWEN_MODEL` to the exact Ollama model tag. Example:

```env
OLLAMA_BASE_URL=http://localhost:11434
AUDITQWEN_MODEL=auditqwen:latest
```

Check that Ollama can see the model:

```bash
ollama list
ollama run auditqwen:latest
```

If the model is not already available in Ollama, import your GGUF model using a `Modelfile`, for example:

```text
FROM ./models/auditqwen.gguf
PARAMETER temperature 0
```

Then run `ollama create auditqwen -f Modelfile` and set `AUDITQWEN_MODEL=auditqwen`.

## 3. Add documents and ingest

Put authorized test documents in `data/documents/`, then run:

```bash
python scripts/ingest_folder.py data/documents
```

Supported inputs: `.pdf`, `.txt`, `.md`. The Chroma database is stored under `storage/chroma/` by default. Re-ingestion uses deterministic chunk IDs and upsert, so identical source files do not create duplicate chunk records.

For scanned PDFs, OCR is not included. OCR them before ingestion or add a separately tested OCR stage. Tables and complex layouts may also need document-specific extraction.

## 4. Start the Streamlit application

```bash
streamlit run frontend/streamlit_app.py
```

Streamlit imports the RAG modules directly, so no FastAPI or Uvicorn process is required. Queries return the validated model answer and retrieved chunks. `context_id` is the query-local citation identifier (`C1`, `C2`, ...); `chunk_id` is the stable persistent index identifier.

The app supports local Ollama or a Hugging Face OpenAI-compatible Inference endpoint:

```env
AUDITQWEN_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
AUDITQWEN_MODEL=auditqwen:latest
```

For Hugging Face:

```env
AUDITQWEN_PROVIDER=huggingface
HUGGINGFACE_API_BASE=https://router.huggingface.co/v1
HUGGINGFACE_MODEL=abwahab07/auditqwen-4b-grpo-full-audit
HUGGINGFACE_TOKEN=hf_...
```

The Hugging Face repository is a PEFT LoRA adapter, not a standalone chat model. It must be hosted by an endpoint that already provides the matching `unsloth/Qwen3-4B-bnb-4bit` base model and loads the adapter.

## 5. Evaluate retrieval separately

Create a JSONL file based on `data/eval/retrieval_eval.example.jsonl`. Each row should contain:

```json
{"example_id":"q1","question":"What is the annual leave entitlement?","relevant_chunk_ids":["stable_chunk_id_0000"]}
```

The `relevant_chunk_ids` must be manually/independently labelled relevant source chunks, not generated from the retriever's own output.

Run:

```bash
python scripts/evaluate_retrieval.py data/eval/retrieval_eval.jsonl --k 5
```

This reports Recall@K, Precision@K and MRR. For a labelled end-to-end set, copy `data/eval/rag_eval.example.jsonl`, replace placeholders with stable chunk IDs, and run `python scripts/evaluate_rag.py data/eval/rag_eval.jsonl --k 5`. The end-to-end script reports status metrics, retrieval metrics and optional citation-ID overlap. Citation-ID overlap is not semantic claim-evidence support; that requires a separately labelled claim-to-evidence evaluation set and ideally human review.

## 6. Run tests

```bash
pytest -q
```

## Important research controls

- Keep retrieval settings fixed when comparing base, SFT and GRPO models. Feed identical retrieved contexts to each model for controlled generator comparisons.
- Evaluate retrieval independently. If the source evidence exists but retrieval misses it, record a retrieval failure; do not attribute it automatically to the language model.
- Do not treat citation-ID validity as proof that a citation semantically supports a claim.
- This baseline uses one embedding model, character-based chunking, cosine similarity and fixed top-k. Do not tune these on the final held-out test set.
- No reranker, hybrid BM25 retrieval, OCR, access-control filtering, document version precedence engine, or production security layer is included yet.
- The conflict policy is prompt-level. Real enterprise deployments should add explicit metadata and precedence rules (document authority, scope, effective dates, version/supersession) and test them.
- The starter rejects citations outside the retrieved context. It does not yet prove that each cited chunk entails the associated claim.
- Do not index confidential documents into an environment that is not approved for that data.

## Project layout

```text
app/
  auditqwen.py       Ollama client + output/citation validation
  config.py          environment configuration
  ingestion.py       PDF/TXT/MD extraction and chunking
  metrics.py         retrieval and status metrics
  prompting.py       AuditQwen system/user prompt
  rag.py             retrieval-generation orchestration
  schemas.py         strict response models
  vector_store.py    embedding and Chroma persistence
scripts/
  ingest_folder.py
  evaluate_retrieval.py
  evaluate_rag.py
tests/
  test_core.py
data/
  documents/
  eval/
```

## Next research-grade additions

1. Document metadata schema for owner, authority, scope, effective date and supersession.
2. Independent labelled retrieval test set and claim-evidence support labels.
3. Hybrid retrieval (BM25 + dense) and reranking as separately controlled baselines.
4. Per-document extraction diagnostics and OCR for scanned files.
5. Access-control-aware retrieval, audit logs, retention controls and deployment hardening before real enterprise data.
