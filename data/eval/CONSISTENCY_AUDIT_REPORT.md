# Document Consistency and Quality Audit

## Build summary
- Enterprise documents generated: 30
- Unique document IDs: 30
- Unique Markdown paths: 30
- Department folders: 7
- Designed evaluation scenarios: 16
- Statuses: 28 active; 2 superseded; 0 draft

## Automated checks
- PASS — all document IDs are unique.
- PASS — all relative file paths are unique and resolve to a Markdown file.
- PASS — each document contains required metadata fields and at least three substantive sections.
- PASS — all evaluation evidence references resolve to an existing document ID.
- PASS — superseded status is consistent with the two documented replacement relationships.
- PASS — evaluation material is stored outside the ingestion folder.
- PASS — all last-revised dates are on or before their effective dates.

## Deliberate disagreement
The domestic travel allowance provisions in NMX-HR-003, NMX-FIN-003 and NMX-HR-007 overlap for permanent employees in grades N1–N7 travelling domestically overnight from 2026-04-01. The stated rates differ. No precedence or supersession rule resolves the disagreement. This is intentional and is recorded in the separate evaluation reference.

## Resolvable apparent differences
- NMX-HR-006 is a 2025-only travel circular, expressly replaced from 2026-01-01 by NMX-HR-003.
- NMX-IT-004 is a legacy password standard, expressly replaced from 2026-02-01 by NMX-IT-002.
- NMX-OPS-005 governs approved maintenance-contractor technicians only, not Nexus employees generally.
- NMX-CON-001 sets a supplier-specific contractual payment deadline; NMX-FIN-002 distinguishes the internal Friday payment run from the contractual due date.

## Evidence sufficiency checks
- Direct-answer scenarios cite one operative clause.
- Multi-hop scenarios cite the required joining documents and sections.
- Abstention scenarios ask for facts not present in the corpus (individual salary, supplier bank account number and numeric plant capacity).
- The scenario guide identifies the intended evidence and expected status separately from the ingestible documents.

## Unresolved issues and limitations
1. The travel allowance conflict is intentionally unresolved; a production business would need an authorised clarification or amendment before processing affected claims.
2. The company documents refer to applicable Pakistani law, insurer schedules and contract schedules without reproducing every external instrument. Exact questions about omitted statutory durations, insurer exclusions or Schedule A/B values must abstain.
3. The corpus is designed for model evaluation and is not a statistically representative sample of real Pakistani manufacturing documentation.
4. The automated audit validates structure, identifiers, dates, evidence references and designed scenario logic. It does not replace human legal, tax, safety or operational review.

## Recommended RAG handling
Preserve document ID, version, status and effective date in chunk metadata. Filter or rank by the question's temporal scope; do not silently discard superseded documents because historical questions may require them. Keep `nexus_evaluation_reference/` out of the vector index and lexical search corpus.
