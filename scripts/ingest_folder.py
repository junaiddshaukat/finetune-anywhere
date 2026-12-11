import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import load_documents, SUPPORTED_EXTENSIONS
from app.vector_store import add_records

parser = argparse.ArgumentParser(description="Ingest PDF, TXT, and Markdown files into the local Chroma index")
parser.add_argument("folder", nargs="?", default="data/documents")
args = parser.parse_args()
folder = Path(args.folder)
if not folder.exists():
    raise SystemExit(f"Folder does not exist: {folder}")
paths = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
records = load_documents(paths)
count = add_records(records)
print(f"Processed {len(paths)} files; upserted {count} chunks.")
print(f"Indexed document IDs: {sorted({r['document_id'] for r in records})}")
