.PHONY: install test api ingest
install:
	pip install -r requirements.txt

test:
	pytest -q

api:
	uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload

ingest:
	python scripts/ingest_folder.py data/documents
