"""Evaluate retrieval using JSONL rows with question and relevant_chunk_ids.

Example row:
{"example_id":"q1","question":"How many days...","relevant_chunk_ids":["abc123_0000"]}
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.metrics import retrieval_metrics
from app.vector_store import search

parser = argparse.ArgumentParser()
parser.add_argument("dataset", default="data/eval/retrieval_eval.jsonl")
parser.add_argument("--k", type=int, default=settings.top_k)
args = parser.parse_args()

rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
per_example = []
for row in rows:
    found = search(row["question"], args.k)
    scores = retrieval_metrics([x["chunk_id"] for x in found], row["relevant_chunk_ids"], args.k)
    per_example.append(scores)

keys = list(per_example[0]) if per_example else []
summary = {key: sum(item[key] for item in per_example if item[key] is not None) / max(1, sum(item[key] is not None for item in per_example)) for key in keys}
print(json.dumps({"n": len(rows), "k": args.k, "mean": summary, "per_example": per_example}, indent=2))
