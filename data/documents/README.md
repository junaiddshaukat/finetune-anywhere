# Nexus Manufacturing (Pvt.) Ltd. — Synthetic Enterprise Knowledge Base

## Research-use notice
This entire corpus is **synthetic**. Nexus Manufacturing (Pvt.) Ltd., all named suppliers, employees, approvals, contract terms, transactions and operational arrangements are fictional. The content is designed for controlled RAG experiments; it is not legal, tax, HR, safety or operational advice and does not represent a measured distribution of real Pakistani enterprise documents.

## Company profile
Nexus Manufacturing is a fictional Pakistani industrial manufacturer operating a plant in Multan and a head office in Lahore. Its functions are HR and Administration, Finance and Accounts, Procurement, Operations and Manufacturing, IT and Information Security, and Legal and Compliance. Currency is PKR. Dates use ISO `YYYY-MM-DD`; working-day references mean the company's normal working calendar, excluding notified public holidays and scheduled weekly rest days.

## Folder layout
- `hr/` — leave, attendance, travel, reimbursements, benefits and historical HR circulars
- `finance/` — delegation, accounts payable, reimbursement controls, cash management and close
- `procurement/` — sourcing, purchase orders, supplier qualification and receipt controls
- `contracts/` — fictional supplier/service agreements
- `operations/` — production, maintenance, safety, quality and contractor access
- `it_security/` — identity, authentication, classification, retention and incident response
- `compliance/` — records retention, internal audit and conduct
- `document_index.csv` — metadata and relative paths for all enterprise documents

## Ingestion guidance
Ingest only the seven department folders and their Markdown files. Do **not** ingest the evaluation material distributed separately in `nexus_evaluation_reference/`. The index is metadata, not an authoritative policy source. Preserve document IDs and metadata in chunk metadata. Recommended chunk metadata: `document_id`, `department`, `version`, `effective_date`, `status`, `section_heading`, and `relative_path`.

For time-sensitive questions, retrieve both the substantive rule and its status/effective-date metadata. A superseded document may be relevant to a historical-period question but must not be applied to a later period. A draft, if added in future, should not be treated as operative unless the question asks about drafts.

## Authority and precedence
Applicable Pakistani law prevails over company policy. Within the company, a signed contract governs its own parties and scope where it expressly sets a different commercial term. The finance approval matrix governs internal spending authority; it does not silently amend supplier contract payment terms. A later effective policy replaces an earlier one only where the later document expressly supersedes it or clearly states a replacement. Department-specific instructions apply only to their stated population and activity.

There is one deliberately unresolved, same-scope policy disagreement in the current corpus: the domestic travel allowance values in `NMX-HR-003` and `NMX-FIN-003` for travel commencing on or after 1 April 2026. A separate HR circular, `NMX-HR-007`, adds another current schedule for the same employee grades and travel scope. None of these documents states precedence over the others. Treat the applicable amount question as a genuine conflict rather than choosing a department or a later-looking value. The exact expected evidence is in the separate evaluation reference, not in the enterprise documents.

## Synthetic scenario design
The corpus supports:
- directly answerable single-document questions;
- multi-hop questions requiring policy/contract joins;
- abstention where no source specifies the requested fact;
- genuine conflicts where equally applicable current clauses disagree;
- resolvable apparent conflicts involving historical supersession, employee population, or contract-specific scope.

No scenario labels or answer keys are embedded in individual enterprise documents.
