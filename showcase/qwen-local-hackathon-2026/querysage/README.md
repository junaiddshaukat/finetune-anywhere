# QuerySage

A fine-tuned Qwen3-0.6B that debugs MySQL 8 queries on a laptop CPU. Code, data, notebook and results: [kinza7124/querysage](https://github.com/kinza7124/querysage).

**Try it in your browser:** [querysage-nu.vercel.app](https://querysage-nu.vercel.app). The Q8_0 model runs inside the page with llama.cpp compiled to WebAssembly, so nothing is sent to a server.

## What it does

A developer pastes a broken query, and optionally the MySQL error. QuerySage returns JSON with the error type, the cause in plain English, the smallest corrected query and an explanation of the fix. In the companion app, Live mode first runs the query on your MySQL database to capture the exact error. It then tests the fix inside a transaction that is rolled back. Paste mode needs no database: you paste the `CREATE TABLE` statements instead.

## Why we built it

MySQL error messages say what broke, not how to fix it. Errors such as ONLY_FULL_GROUP_BY, aggregates in WHERE, or SQL Server habits like `TOP` and `ISNULL` cost learners and developers real time. General chat models can explain SQL, but they need the cloud, which means sending your schema out.

A 0.6B model runs privately on a laptop, but the base model is weak at this task. It fixed only 34% of held-out bugs and often returned the broken query unchanged. Fine-tuning taught it the error taxonomy, the MySQL dialect and a strict output format.

## Dataset

- **Sources:** working text-to-SQL queries from [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache-2.0) and [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC-BY-4.0, built from WikiSQL and Spider).
- **Method:** a script injects one bug from 23 MySQL error types into a working query, plus a no-error class.
- **Verification:** every broken query was run on a real MySQL 8 server. It was kept only if MySQL raised the expected error code. The correct query had to run too. Of 44,540 source queries, 33,849 ran on MySQL 8.
- **Labels:** cause and explanation come from per-type templates filled with the real table and column names.
- **Splits:** held out, so no test query appears in training. Gretel queries are split by domain (14 test domains never seen in training) and Spider/WikiSQL queries by schema. 7,940 train, 447 validation and 736 test examples. There are also 55 hand-written real-world bugs on MySQL's Sakila sample database (`test_real`).
- **License:** CC-BY-SA-4.0. Card and files: [dataset/querysage-mysql-debug](https://github.com/kinza7124/querysage/tree/main/dataset/querysage-mysql-debug). The build pipeline is in `dataset/pipeline/`.

## Training

- **Tool and platform:** Unsloth on a free Google Colab Tesla T4.
- **Base:** `Qwen/Qwen3-0.6B`, chat template with thinking mode off.
- **Method:** LoRA, rank 16, alpha 32, on all attention and MLP projections. 2 epochs, learning rate 2e-4 with cosine decay, effective batch 16, fp16, loss on the answer tokens only.
- **Measured run:** 36.2 minutes, 3.16 GB peak VRAM, final train loss 0.082.
- **Export:** merged and converted to GGUF Q8_0 and Q4_K_M with Unsloth and llama.cpp.
- **Notebook:** [train/querysage_finetune.ipynb](https://github.com/kinza7124/querysage/blob/main/train/querysage_finetune.ipynb). It covers baseline evaluation, training, evaluation and export.

## Run it locally

Tested on Windows with Python 3.11. You need about 1.5 GB of free RAM for Q8_0, or about 1 GB for Q4_K_M. Context length is 4,096 tokens.

```bash
pip install "huggingface_hub>=0.30" "llama-cpp-python>=0.3.9" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
hf download Kinzaaa/QuerySage-Qwen3-0.6B-GGUF querysage-Q8_0.gguf --local-dir .
```

```python
from llama_cpp import Llama

SYSTEM = (
    "You are QuerySage, a MySQL 8 debugging assistant. Given a database schema, a SQL query "
    "and optionally the MySQL error it produced, find the bug, fix it with the smallest "
    "possible change, and explain the fix. Respond ONLY with a JSON object with the keys "
    '"error_type", "cause", "fixed_query" and "explanation". If the query is already '
    'correct, use "error_type": "no_error" and return the query unchanged.'
)
USER = """### Schema
CREATE TABLE rental (rental_id INT PRIMARY KEY, customer_id SMALLINT UNSIGNED);

### Query
SELECT customer_id, COUNT(*) AS rentals FROM rental WHERE COUNT(*) > 40 GROUP BY customer_id;

### Error
ERROR 1111 (HY000): Invalid use of group function"""

llm = Llama(model_path="querysage-Q8_0.gguf", n_ctx=4096, verbose=False)
prompt = (
    f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{USER}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
out = llm.create_completion(prompt, max_tokens=512, temperature=0, stop=["<|im_end|>"])
print(out["choices"][0]["text"])
```

This is the exact system prompt used in training, from [`dataset/pipeline/prompt.py`](https://github.com/kinza7124/querysage/blob/main/dataset/pipeline/prompt.py). The full web app (FastAPI and React, with live-database verification) is set up in [docs/LOCAL_SETUP.md](https://github.com/kinza7124/querysage/blob/main/docs/LOCAL_SETUP.md). An Ollama `Modelfile` is in `deploy/`.

## Before and after

We count a fix as correct only if the fixed query runs on MySQL 8 and returns the same rows as the reference query. Every prediction was executed. Base and fine-tuned models got the same prompts.

| Held-out set | Qwen3-0.6B | QuerySage |
| --- | ---: | ---: |
| Fix accuracy, 735 test queries from unseen domains and schemas | 34.1% | 90.3% |
| Fix accuracy, 55 hand-written Sakila bugs | 36.4% | 87.3% |
| Error type correct, test | 13.6% | 91.6% |
| Valid JSON, test | 97.4% | 100% |

On the 55 real-world bugs, the base model fixes 20 and QuerySage fixes 48.

Example from `test_real` (id `qs-real-036`, shown in `model.yaml`): the base model labels the error, then returns the broken query unchanged, so it still fails. QuerySage moves `COUNT(*) > 40` into a `HAVING` clause, and that query returns the correct 5 rows on Sakila.

Local GGUF speed on the 55 real-world bugs, laptop CPU with no GPU:

| File | Error type correct | Exact fix match | Median time |
| --- | ---: | ---: | ---: |
| Q8_0, 639 MB | 90.9% | 78.2% | 4.4 s |
| Q4_K_M, 397 MB | 85.5% | 78.2% | 3.1 s |

**Limitations:**
- On queries that are already correct, the fine-tuned model reports a false error 13.6% of the time (base: 1.7%).
- It is weakest on INSERT column and value count mismatches (43%) and ONLY_FULL_GROUP_BY (67%).
- The synthetic test set shares templates with training, so the hand-written Sakila set is the fairer check.

All metrics and every prediction are in [results/](https://github.com/kinza7124/querysage/tree/main/results).

## What we learned

- **What helped:** verifying every example on a real MySQL server mattered most. 8,572 source queries were themselves broken under MySQL 8 defaults, often through ONLY_FULL_GROUP_BY or ambiguous columns. Without the check, they would have taught wrong fixes. A domain-held-out split and a hand-written real-world set kept the evaluation honest.
- **What failed or needed care:** string matching undercounts correct fixes written differently, so we score by executing every fix. Data-changing queries needed a fixed timestamp and reset counters to compare results reliably. The model sometimes writes raw newlines inside `fixed_query`, so the app parses JSON leniently.
- **What remains uncertain:** behavior on very large schemas, on error types outside the 23 classes, and the higher false-alarm rate on queries that are already correct.

## Team

- Kinza Afzal ([@kinza7124](https://github.com/kinza7124))

Credits: Qwen team for Qwen3-0.6B, Unsloth, llama.cpp and llama-cpp-python, Gretel and the sql-create-context, WikiSQL and Spider authors, and MySQL's Sakila sample database.
