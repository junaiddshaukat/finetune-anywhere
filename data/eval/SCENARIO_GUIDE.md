# Evaluation Reference — Restricted from RAG Ingestion

This directory contains expected statuses, answers, evidence references, deliberate conflict records and supersession records. Keep it outside the indexed enterprise corpus and expose it only to the evaluation harness.

Each evidence entry names a document ID and section heading. Resolve the document ID through `nexus_manufacturing/document_index.csv`; the cited section text is in that Markdown document.

`ANSWER` examples include direct and multi-hop evidence. `ABSTAIN` examples intentionally request facts absent from the corpus. `CONFLICT` is reserved for the current domestic travel allowance schedules. Apparent conflicts are answerable after applying dates, scope or the distinction between contractual due dates and internal payment-run cadence.

The evaluation file is an authored test set, not a claim about real-world prevalence.
