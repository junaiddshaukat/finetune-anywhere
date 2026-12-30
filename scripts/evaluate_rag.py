"""End-to-end evaluation on a labelled JSONL set.

Required per row: example_id, question, expected_status, relevant_chunk_ids.
Optional: gold_citation_chunk_ids (stable persistent chunk IDs).
Citation-ID metrics here are alignment metrics only, not semantic entailment.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.metrics import retrieval_metrics, classification_metrics
from app.rag import ask

parser = argparse.ArgumentParser()
parser.add_argument("dataset", default="data/eval/rag_eval.jsonl")
parser.add_argument("--k", type=int, default=5)
args = parser.parse_args()
rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]

gold_status, predicted_status = [], []
retrieval_rows = []
citation_tp = citation_fp = citation_fn = 0
failures = []
for row in rows:
    try:
        result = ask(row["question"], args.k)
        answer = result["answer"]
        gold_status.append(row["expected_status"])
        predicted_status.append(answer["status"])
        retrieved = result["retrieved_chunks"]
        retrieval_rows.append(retrieval_metrics(
            [chunk["chunk_id"] for chunk in retrieved],
            row.get("relevant_chunk_ids", []), args.k,
        ))
        if "gold_citation_chunk_ids" in row:
            context_to_stable = {chunk["context_id"]: chunk["chunk_id"] for chunk in retrieved}
            predicted_ids = {
                context_to_stable[citation]
                for claim in answer["claims"]
                for citation in claim["citations"]
                if citation in context_to_stable
            }
            gold_ids = set(row["gold_citation_chunk_ids"])
            citation_tp += len(predicted_ids & gold_ids)
            citation_fp += len(predicted_ids - gold_ids)
            citation_fn += len(gold_ids - predicted_ids)
    except Exception as exc:
        failures.append({"example_id": row.get("example_id"), "error": str(exc)})

summary = {
    "n_total": len(rows),
    "n_successful": len(gold_status),
    "n_failures": len(failures),
    "status": classification_metrics(gold_status, predicted_status) if gold_status else None,
    "retrieval_mean": {},
    "citation_id_micro": None,
    "failures": failures,
}
if retrieval_rows:
    for key in retrieval_rows[0]:
        vals = [r[key] for r in retrieval_rows if r[key] is not None]
        summary["retrieval_mean"][key] = sum(vals) / len(vals) if vals else None
if citation_tp + citation_fp + citation_fn:
    p = citation_tp / (citation_tp + citation_fp) if citation_tp + citation_fp else 0.0
    r = citation_tp / (citation_tp + citation_fn) if citation_tp + citation_fn else 0.0
    summary["citation_id_micro"] = {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "warning": "Citation-ID overlap is not a semantic claim-evidence support metric.",
    }
print(json.dumps(summary, indent=2))
