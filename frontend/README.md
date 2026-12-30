# AuditQwen Streamlit frontend starter

## Run

1. Install dependencies:
   `pip install -r requirements.txt` from the project root

2. Start the frontend from the project root:
   `streamlit run frontend/streamlit_app.py`

The frontend calls the local RAG modules directly; no separate backend server is required.

## Important integration notes

The frontend uses `app.rag.ask()` for questions and `app.ingestion.load_documents()` plus `app.vector_store.add_records()` for uploads.

The Evidence Explorer expects optional response fields such as `retrieved_chunks`, `context`, or `sources`. Add these to your backend response if you want full source text and metadata displayed.

No benchmark scores or live system metrics are fabricated. The training configuration displayed is project-reported and should be checked against the final run summaries before a public demo.
