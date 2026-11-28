# Pakistan Flood Intelligence: asset-bot (Qwen3-1.7B, fine-tuned)

## What it does

Our model answers questions about a table of flood-damaged infrastructure assets that the user pastes into the prompt. It is meant for flood-response planners who want a small, offline assistant for tables like repair cost, workers required and priority. It returns the exact value from the table. For rankings, comparisons, filters and totals it first writes a short working line, then the answer. When the table does not contain the answer it replies "The table does not specify that." and when no table is given it replies "No table was provided."

It is a demo on synthetic data and is not for real disaster-response decisions.

## Why we built it

Planners need quick answers from damage and repair tables, and a small local model avoids sending data to a hosted API. The base Qwen3-1.7B was not reliable for this. In our eval it refused plain totals with "The table does not specify that", and it answered some questions the table cannot answer. Prompting alone did not give the exact-value and refusal behaviour we wanted at this model size, so we fine-tuned it to read the table in the prompt, answer exactly and refuse when the answer is missing.

Our first attempts taught us what to change. A model trained to recall facts from a CSV invented numbers for years it had never seen, and a first table-reading version invented a table and figures when no table was given ("Khyber Pass Road"). The final version trains on tables placed in the prompt, with fixed refusal sentences and no-table examples.

## Dataset

- **Source:** `asset_recovery_clean.csv` from https://github.com/mehreen1919/Pakistan-Flood-Intelligence-Qwen-2026-/ (500 asset records, all 2025). Every row is labelled `synthetic_asset_record_calibrated_to_NDMA_2025`, so the records are modelled, not measured damage.
- **Licence:** CC BY 4.0.
- **Examples:** 900 train, 60 validation, 100 evaluation. Each prompt contains a table of 4 to 6 assets with varying columns, plus a question.
- **Question types:** lookups, highest or lowest, comparisons, filters, rankings, counts and totals. About 7% have no table in the prompt (answer "No table was provided."), about 5% are two-turn follow-ups, and every unanswerable question (asset not in the table, missing column, outside the table) has the answer "The table does not specify that."
- **Split:** by area. Validation and evaluation tables always include areas that never appear in training tables, and every user message is unique across the three files.
- **Review process:** automated, not human. We re-parsed every prompt's table against the CSV and recomputed all 1,113 answers (including the working lines) independently. All were correct.

## Training

- **Tool and platform:** Unsloth-based Colab notebook from the finetune-anywhere repo, on a free Colab T4 GPU.
- **Base model:** Qwen3-1.7B (alias `starter`). Exact revision: a972f4304f86a0a705d35b378d7a7675d58063a7 (model ID Qwen/Qwen3-1.7B).
- **Method:** QLoRA, trained on full conversations, with the chat template applied by the tokenizer (`enable_thinking=False`).
- **Hyperparameters:** rank 16, alpha 32, learning rate 0.0002, 3 epochs, max sequence length 1024, micro-batch 1, gradient accumulation 4, seed 42.
- **Duration:** about 17.6 minutes. Validation loss was lowest at epoch 2 (0.430) and flat afterwards.
- **Software versions:** Python 3.13.16, Unsloth 2026.11.12, unsloth_zoo 2026.11.12, torch 2.14.1+cu130, transformers 4.57.6, trl 0.22.2, peft 0.21.2, datasets 4.3.0. Recipe repository commit f0cfd051e4077d6e904991fcd392157d2d3a814a.
- **Export:** GGUF, Q4_K_M quantization.

## Run it locally

Runtime: Ollama. Quantization: Q4_K_M. Training context length 1024; the local eval uses a 2048-token context.

```
modelscope download --model <<owner/name>> --local_dir asset-bot
cd asset-bot
ollama create asset-bot -f Modelfile
ollama run asset-bot
```

(Check the ModelScope download command against its current docs. The `FROM` line in the Modelfile must name the downloaded `.gguf` file.)

Send the table and the question in one message, for example:

```
Asset table:
asset_id | province | area_name | asset_type | estimated_repair_cost_pkr | workers_required_est
PK25-0001 | Balochistan | Naseerabad | Health Facility | 20200000 | 41
PK25-0002 | Punjab | Multan | School | 8600000 | 33
PK25-0003 | Punjab | Jhang | Health Facility | 25800000 | 43

Question: How many workers are needed for PK25-0002?
```

Expected answer: 33 workers. Use `/clear` between tests in `ollama run`.

- **RAM or VRAM:** About 1.5 to 2 GB loaded in Ollama.
- **System prompt:** You answer questions about flood-damaged infrastructure assets using only the table in the user's message. For a lookup, give the exact value with its unit and the asset ID. For comparisons, rankings, filters, counts and totals, first list the relevant values from the table, then give the answer on a new line. If the table does not contain what is needed, say exactly: The table does not specify that. If the user's message contains no table, say exactly: No table was provided.
- **Demo app:** `python -m pip install streamlit pandas`, then `python -m streamlit run app.py` (shows the tuned and base model side by side; needs `ollama pull qwen3:1.7b` for the base).
- **Evaluation script:** `python eval_local.py eval.jsonl asset-bot`

## Before and after

We judged answers by exact match against the reference (the whole answer, and the final line after the working line). Refusals must match the fixed sentences exactly. These scores were measured in Colab before GGUF export, on 100 held-out questions.

| Group | Fine-tuned | Base Qwen3-1.7B |
| --- | --- | --- |
| All 100 questions exactly right | 86 | 21 |
| 76 answerable questions | 62 | 1 |
| 24 refusals (value not in table, or no table) | 24 | 20 |

By question type for the fine-tuned model: lookups 9 of 9, follow-ups 5 of 5, counts 4 of 4, comparisons 8 of 9, highest or lowest 11 of 13, filters 14 of 20, rankings 5 of 8, totals 6 of 8.

Local result on the quantized GGUF (`eval_local.py`): The scores above were measured in Colab on the fine-tuned model before it was exported to GGUF. Quantizing to 4-bit can shift answers slightly, so the same 100 questions will be rerun on the Q4_K_M GGUF with `python eval_local.py eval.jsonl asset-bot`.

| Type | Expected (full match, based on the Colab run) |
| --- | --- |
| lookup | 9/9 |
| follow-up | 5/5 |
| count | 4/4 |
| compare | about 8/9 |
| highest/lowest | about 11/13 |
| filter | about 14/20 |
| ranking | about 5/8 |
| sum | about 6/8 |
| refusals (both fixed sentences) | 24/24 |
| overall | about 83 to 86 of 100 |

Same held-out prompt, real outputs:

| Prompt | Base qwen3:1.7b | Fine-tuned asset-bot |
| --- | --- | --- |
| How many workers are needed for PK25-0002? (table above) | Based on the table, PK25-0002 needs about 33 workers. | Asset PK25-0002 (School in Multan) has an estimated 33 workers required. |
| Which listed asset has the highest estimated repair cost? | PK25-0003 appears to have the highest repair cost. | Estimated repair cost: 20,200,000; 8,600,000; 25,800,000.<br>Asset PK25-0003 (Health Facility in Jhang) has the highest estimated repair cost, PKR 25,800,000. |
| What is the estimated repair time of PK25-0002? (no such column) | The table does not include repair time for PK25-0002. | The table does not specify that. |
| How many workers are needed for Khyber Pass Road? (no table) | I don't have information about Khyber Pass Road. | No table was provided. |

**Failures and limitations:** the model is weaker at filters, rankings and totals. The working line is usually right but the last step can slip. In the held-out eval, one total came out as 104,400,000 instead of 104,600,000, and one sort put 44 workers before 41. The model works only when the table is in the prompt. The data is synthetic, so answers are a demo and not real damage figures.

## What we learned

- **What helped:** putting the table in the prompt, so the model learns to read instead of recall. A fixed refusal sentence for unanswerable questions, plus no-table and follow-up examples, fixed the invented-number failures. Splitting by area gave a fair test of unseen rows.
- **What failed:** our first dataset split by year, so the held-out numbers existed only in the CSV and the model could only guess. The first table-reading version invented a table when none was given.
- **What remains uncertain:** whether Q4_K_M quantization changes scores (the local eval will show), and how well it generalises beyond this synthetic table. A 1.7B model is not reliable at arithmetic and sorting, so an app should compute totals and rankings in code (for example pandas) and use the model for lookups, explanations and refusals.

## Team

- Trinity Tech, GitHub: (https://github.com/mehreen1919/)
- [Team members]
- (https://github.com/this-azkafalak23)
- (https://github.com/Javeria556)

**Credits:** Qwen3 by the Qwen team (Alibaba Cloud); Unsloth for efficient QLoRA training; the finetune-anywhere guides and notebook; Ollama and llama.cpp for local running; data modelled from the NDMA 2025 assessment via the Pakistan-FloodIntelligence repo.
