# FormulaLM

- **Author:** Abu Bakar ([@abubakarp789](https://github.com/abubakarp789); Hugging Face & ModelScope: `abubakar56`)
- **Repository:** [github.com/abubakarp789/FormulaLM](https://github.com/abubakarp789/FormulaLM) (`MIT` code & synthetic data)
- **Models (`Apache-2.0`):**
  - Hugging Face: [GGUF (`v3 Q5_K_M` shipped)](https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-gguf) · [v3 LoRA](https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-lora-v3) · [v2 LoRA](https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-lora-v2) · [v1 LoRA](https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-lora)
  - ModelScope: [GGUF (`v3 Q5_K_M` shipped)](https://www.modelscope.ai/models/abubakar56/formulalm-qwen3-1.7b-gguf) · [v3 LoRA](https://www.modelscope.ai/models/abubakar56/formulalm-qwen3-1.7b-lora-v3) · [v2 LoRA](https://www.modelscope.ai/models/abubakar56/formulalm-qwen3-1.7b-lora-v2) · [v1 LoRA](https://www.modelscope.ai/models/abubakar56/formulalm-qwen3-1.7b-lora)
- **Demo video:** [Watch local demo on X](https://x.com/abubakarp56/status/2126392963379179557)

### Why FormulaLM stands out
- **True modest-hardware proof:** benchmarked on a real 2019 **Intel Core i5-8365U, 8 GB RAM, CPU-only (0 GPU)** Windows 11 laptop — shipped **`v3 Q5_K_M` (`1,199.6 MB`)** runs locally in **1,702.5 MB (~1.70 GB) RAM** at **10.7 tok/s** (`Ollama 0.40.18`; `v2 Q5_K_M` loaded in `2.64 s`, `1,476.5 MB` peak RAM, `11.3 tok/s`).
- **Small fine-tuned beats 2.4× larger stock model:** on `test_real_v2` (`N=50`), **1.20 GB FormulaLM `v3` `1.7B` (`90.0%` local CPU / `94.0%` FP16)** outperforms **2.50 GB stock `Qwen3-4B-Instruct-2507` (`56.0%`, `3.04 GB` RAM, `5.5 tok/s`)** by **`+34.0 pp`** (exact McNemar `18/1`, **`p = 7.63e-05`**) at nearly half the RAM and **2.0× faster generation**.
- **Statistically significant on BOTH benchmarks (`p < 0.01`):** on independent NeurIPS 2024 `SpreadsheetBench Verified 400` (`N=56`, real MrExcel forum workbooks), **`v3 Q5_K_M` reaches 17/56 (30.4%, `2.83×` base `1.7B` `10.7%`, exact McNemar `13/2`, `p = 0.0074` vs 0-shot, `p = 0.0034` vs 5-shot)** on local CPU (`18/56 = 32.1%` in FP16), cutting circular self-references by **38%** (`13` → `8`) from `v2` (`12/56 = 21.4%`).
- **Statistically verified quantization engineering + end-to-end tool:** `Q5_K_M` beats `Q4_K_M` (`11/0` on `val`, **`p = 0.0010`**; `18/3` on `test_synthetic`, **`p = 0.0015`**) for only `+143.5 MB`; ships with a Gradio web app (`.xlsx` formula injection & download), a one-command **`formulalm` CLI**, and all 4 artifacts published on **both Hugging Face & ModelScope** (`abubakar56`).

## What it does

FormulaLM is a QLoRA-tuned, `Q5_K_M`-quantized `Qwen/Qwen3-1.7B` model (non-thinking mode) that takes a spreadsheet schema (column letters, headers, types, row bounds) plus a plain-English request and returns a single Excel formula (`=...` only), verified by executing the formula against the workbook. It runs offline on a CPU-only laptop via Ollama, a **one-command CLI (`uv run formulalm`)**, and a local Gradio app supporting held-out sheets, CSV/XLSX uploads (`<= 1 MB`) or pasted headers, and **safe `.xlsx` formula injection & download** (writes the verified formula into an auto-selected summary row or chosen empty cell and exports a ready-to-open `.xlsx` workbook).

## Why I built it

Spreadsheet users usually know the question they want answered (*"How many Brinport sales had Quantity of at least 15?"*) rather than exact `SUMIFS`, `COUNTIFS`, `INDEX`/`MATCH`, or `XLOOKUP` syntax. Cloud LLMs can write formulas, but real spreadsheets often contain payroll, invoices, student grades, or inventory ledgers that cannot be sent to external APIs. Out of the box, base `Qwen/Qwen3-1.7B` only reaches **46.0% (23/50)** zero-shot and **58.0% (29/50)** five-shot execution accuracy on our fresh held-out set (`test_real_v2`), and just **10.7% (6/56)** on unseen `SpreadsheetBench` workbooks. Iterative QLoRA fine-tuning (`v1 → v2 → v3`) raises local CPU execution accuracy to **90.0% (45/50)** on `test_real_v2` and **30.4% (17/56)** on `SpreadsheetBench` while running in **~1.7 GB RAM** locally on CPU.

## Dataset

- **Source & license:** 100% synthetic (`MIT`), generated with fixed `seed=42` across **25 `.xlsx` sheets** spanning 11 domains (**20 training sheets**, **5 held-out test sheets**: `sales_retail_store`, `hr_employee_roster`, `inventory_stock_movements`, `grades_course_scores`, `orders_ecommerce`), covering **36 non-volatile single-sheet Excel functions** with zero personal or scraped data. See [DATASET_CARD.md](https://github.com/abubakarp789/FormulaLM/blob/main/data/DATASET_CARD.md).
- **Splits (`v1 → v2 → v3`):** `train.jsonl` (8,000, v1), `train_v2.jsonl` (9,000, 62 templates), and **`train_v3.jsonl` (10,000 = 6,500 stratified `train_v2` + 3,500 execution-verified synthetic real-workbook-style rows targeting non-row-1 headers, side lookup tables, target-cell anti-circularity, anchored running windows `$D$2:D2`, 2D `INDEX/MATCH/MATCH`, and dynamic wildcards via [`src/data/v3_realwb_generator.py`](https://github.com/abubakarp789/FormulaLM/blob/main/src/data/v3_realwb_generator.py))**. Evaluation splits: frozen `val.jsonl` (500) / `val_v3.jsonl` (700), frozen `test_synthetic.jsonl` (500), `test_real` (80), fresh held-out `test_real_v2` (50), and independent `SpreadsheetBench Verified 400` subset (56). Automated tests enforce zero sheet overlap, zero phrasing-template leakage, zero prompt overlap with any eval split, and 100% executor ground-truth agreement.
- **Authorship & review caveat:** No model-generated paraphrase augmentation or scraped data was used. Templates, phrasing patterns, sheets, and code were written with an AI coding assistant (Google Antigravity) under Abu Bakar's direction, and both `test_real` and `test_real_v2` were AI-drafted with access to the repository (including the v1 error analysis) and reviewed and approved by Abu Bakar on 26 November 2026. Therefore `test_real_v2` is **small (`N = 50`, 95% Wilson CIs ~17–20 pp wide, roughly `±9 pp`) and not fully independent** — which is why we also evaluate on the independent human-authored `SpreadsheetBench Verified 400` subset (`N = 56`).

## Training

- **Tool, platform & hardware:** `Unsloth 2026.11.10`–`2026.11.12` (`torch 2.14.1+cu130`, `transformers 4.57.6`, `trl 0.22.2`, `peft 0.21.2`, `bitsandbytes 0.50.2`) on free Google Colab **Tesla T4 (`14.56 GB` VRAM)**.
- **Base model & revision:** `Qwen/Qwen3-1.7B` pinned at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (`Apache-2.0`), strictly non-thinking mode (`enable_thinking=False`).
- **Method & hyperparameters:** 4-bit QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`, all 7 linear projections `q/k/v/o/gate/up/down_proj`), `train_on_responses_only=True`, effective batch size 16 (`4 × 4`), `adamw_8bit`, cosine schedule, `seed=42`.
  - **`qlora_v1` (`v1-frozen`):** 2 epochs (1,000 steps), `max_seq_length=512`, `lr=2e-4`, **34.6 min**, peak **1.65 GB VRAM**, best `checkpoint-200` (`val_loss = 0.004240`).
  - **`qlora_v2` (`v2-ship`):** 1 epoch (563 steps), `max_seq_length=512`, `lr=1e-4`, `weight_decay=0.05`, **19.0 min**, peak **4.19 GB VRAM**, best `checkpoint-400` (`val_loss = 0.003975`).
  - **`qlora_v3` (`v3-ship`, shipped):** 1 epoch (625 steps, 10,000 rows), `max_seq_length=1024`, `lr=1.5e-4`, `weight_decay=0.05`, **26.1 min** (`1,567 s`), peak **4.24 GB VRAM**, best `checkpoint-300` (**`val_loss = 0.00155`**).
- **Merge & GGUF export:** LoRA adapters merged explicitly into fp16 `Qwen/Qwen3-1.7B@70d244cc` and quantized with `llama.cpp` `b12728`. Prompt-format parity check (`20` fixed examples) confirmed **20/20 (100.0%)** exact output agreement between HF Merged FP16 and GGUF F16.

## Run it locally

- **Tested hardware & runtime:** Windows 11 laptop, **Intel Core i5-8365U, 8 GB RAM, CPU-only (no GPU)**, `Ollama 0.40.18`.
- **Artifact footprint (`v3 Q5_K_M`):** **1,199.6 MB (~1.20 GB)** on disk, **1,702.5 MB** loaded RAM (`1,909.3 MB` peak on 4096-ctx SpreadsheetBench), **10.7 tok/s** (`9.9 tok/s` on SpreadsheetBench), `num_ctx 2048`, `num_predict 96`, `temperature 0`.
- **System prompt:** `You are FormulaLM. Given a spreadsheet schema and a user request, reply with only the Excel formula starting with '='. No explanation, no markdown.`

```bash
# 1. Download v3 Q5_K_M GGUF (1.20 GB) and Modelfile (Hugging Face — or swap for ModelScope links above)
curl -LO https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-gguf/resolve/main/formulalm-qwen3-1.7b-v3-q5_k_m.gguf
curl -LO https://huggingface.co/abubakar56/formulalm-qwen3-1.7b-gguf/resolve/main/Modelfile

# 2. Register in Ollama and run in non-thinking mode (--think=false)
ollama create formulalm -f Modelfile
ollama run --think=false formulalm $'Sheet: sales_retail_store (rows 2..115)\nColumns:\nA: Receipt Code (text)\nB: Sale Date (date)\nC: Store Branch (category)\nD: Item Name (text)\nE: Quantity (integer)\nF: Net Amount (decimal)\n\nRequest: Total Net Amount for the Mirehaven branch'
# Output: =SUMIF(C2:C115,"Mirehaven",F2:F115)  (executes to 10205.82)
```

Optional one-command CLI & local Gradio UI:

```bash
git clone https://github.com/abubakarp789/FormulaLM.git && cd FormulaLM && uv sync

# One-command CLI: generate + execution-verify + inject formula into a real .xlsx file
uv run formulalm "Total Net Amount for Brinport sales" \
  --file data/sheets/sales_retail_store.xlsx --cell K2 --out sales_out.xlsx

# Or launch the local Gradio UI (Windows PowerShell):
.\scripts\run_demo.ps1
```

## Before and after

Every prediction is validated against an allow-list of 36 non-volatile functions and **executed** in Python `formulas 1.3.4` on the `.xlsx` workbook, then compared to an independent pandas ground truth (`tol=1e-6`). Brackets show 95% Wilson CIs (all numbers from [`results/`](https://github.com/abubakarp789/FormulaLM/tree/main/results)).

![Before vs after execution-verified accuracy](charts/headline_accuracy.png)
![Quantization accuracy and local CPU footprint](charts/quant_pareto.png)

### Fresh held-out set (`test_real_v2`, `N = 50`, not fully independent)

| System | Eval Runtime | Size / RAM | Exec. Accuracy (`N = 50`) | Exact Match | Syntax Valid | Exact McNemar vs Local `v3 Q5_K_M` |
|---|---|---:|---:|---:|---:|---|
| Base `Qwen3-1.7B` (0-shot, fp16) | Colab T4 | — | **46.0%** (23/50, `[33.0%, 59.6%]`) | 40.0% | 76.0% | `+44.0 pp` (`23/1`, **`p = 2.98e-06`**) |
| Base `Qwen3-1.7B` (5-shot, fp16) | Colab T4 | — | **58.0%** (29/50, `[44.2%, 70.6%]`) | 46.0% | 88.0% | `+32.0 pp` (`17/1`, **`p = 0.0001`**) |
| **Base `Qwen3-4B-Instruct-2507` (0-shot, `Q4_K_M`)** | **Local CPU Ollama** | **2.50 GB / 3.04 GB** | **56.0%** (28/50, `[42.3%, 68.8%]`) | 22.0% | 66.0% | **`+34.0 pp` (`18/1`, `p = 7.63e-05`)** |
| Fine-tuned `v1` (`v1-frozen`, fp16) | Colab T4 | 66.6 MB LoRA | **88.0%** (44/50, `[76.2%, 94.4%]`) | 82.0% | 100.0% | — |
| Fine-tuned `v2` (`v2-ship`, fp16) | Colab T4 | 66.6 MB LoRA | **88.0%** (44/50, `[76.2%, 94.4%]`) | 86.0% | 100.0% | — |
| FormulaLM `v2 Q5_K_M` GGUF | Local CPU Ollama | 1.20 GB / 1.48 GB | **86.0%** (43/50, `[73.8%, 93.0%]`) | 84.0% | 100.0% | `+4.0 pp` (`2/0`, `p = 0.5000`) |
| **FormulaLM `v3 Q5_K_M` GGUF (Shipped)** | **Local CPU Ollama** | **1.20 GB / 1.70 GB** | **90.0%** (45/50, `[78.6%, 95.7%]`) | **84.0%** | **100.0%** | **Shipped (10.7 vs 5.5 tok/s, 2.0× faster than 4B)** |
| **FormulaLM `v3` (Merged FP16)** | **Colab T4** | **66.6 MB LoRA** | **94.0%** (47/50, `[83.8%, 97.9%]`) | **88.0%** | **100.0%** | vs 4B: `+38.0 pp` (`19/0`, **`p = 3.81e-06`**) |

### External real-world benchmark (`SpreadsheetBench Verified 400`, `N = 56`, same-size `1.7B`, local CPU)

To measure true out-of-distribution transfer beyond synthetic data, we deterministically filtered [`KAKA22/SpreadsheetBench`](https://huggingface.co/datasets/KAKA22/SpreadsheetBench) (`spreadsheetbench_verified_400`, NeurIPS 2024, `CC-BY-SA-4.0`, pinned `ab0b742b` — real MrExcel/ExcelForum human-authored workbooks & questions) to **56** single-sheet `Cell-Level Manipulation` formulas inside our 36 allowed functions (`<= 20` cols, `56/56` verified gold execution, circular-reference guarded), SHA-256 frozen **before** inference ([`data/external_bench/README.md`](https://github.com/abubakarp789/FormulaLM/blob/main/data/external_bench/README.md)):

| System (`1.7B`, Local CPU `i5-8365U`, `Ollama 0.40.18`) | N | Correct | **Exec. Accuracy (95% CI)** | Syntax Valid | Single-Cell | Col-Fill | Avg Latency | Gen tok/s | Peak RAM |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-1.7B` (0-shot, Q4_K_M) | 56 | 6/56 | **10.7%** `[5.0%, 21.5%]` | 67.9% | 2/11 (18.2%) | 4/45 (8.9%) | 10.89 s | 9.8 | 2,986 MB |
| Base `Qwen3-1.7B` (5-shot, Q4_K_M) | 56 | 6/56 | **10.7%** `[5.0%, 21.5%]` | 64.3% | 1/11 (9.1%) | 5/45 (11.1%) | 11.65 s | 8.8 | 2,012 MB |
| FormulaLM `v2 Q5_K_M` (0-shot, CPU) | 56 | 12/56 | **21.4%** `[12.7%, 33.8%]` | **89.3%** | 3/11 (27.3%) | 9/45 (20.0%) | 12.16 s | 9.0 | 2,006 MB |
| **FormulaLM `v3 Q5_K_M` (Shipped, 0-shot, CPU)** | 56 | **17/56** | **30.4%** `[19.9%, 43.3%]` | **87.5%** | **4/11 (36.4%)** | **13/45 (28.9%)** | 11.70 s | **9.9** | **1,909 MB** |
| *FormulaLM `v3` (Merged FP16, Colab T4 ref)* | 56 | *18/56* | ***32.1%*** `[21.4%, 45.2%]` | *87.5%* | — | — | — | — | — |

On unseen messy real-world forum sheets, **shipped `v3 Q5_K_M` achieves 2.83× Base `Qwen3-1.7B` accuracy** (`30.4%` vs `10.7%`, exact McNemar `13/2`, **`p = 0.0074`** vs 0-shot; `12/1`, **`p = 0.0034`** vs 5-shot — statistically significant at `p < 0.01`) and lifts syntax validity from `67.9%` to **87.5%** (**`p = 0.0127`** vs 0-shot; **`p = 0.0072`** vs 5-shot). Decomposing all 56 tasks without filtering ([`error_taxonomy.md`](https://github.com/abubakarp789/FormulaLM/blob/main/results/external_bench/error_taxonomy.md)):

| Breakdown (All 56 Frozen Tasks) | Base `1.7B` (0-shot) | Base `1.7B` (5-shot) | `v2 Q5_K_M` | **`v3 Q5_K_M` (Shipped)** |
|---|---:|---:|---:|---:|
| **Correct (exact execution match)** | 6 (10.7%) | 6 (10.7%) | 12 (21.4%) | **17 (30.4%)** |
| Valid execution, wrong range / logic | 15 (26.8%) | 16 (28.6%) | 22 (39.3%) | **18 (32.1%)** |
| **Circular self-reference to target cell** | 15 (26.8%) | 13 (23.2%) | 13 (23.2%) | **8 (14.3%) — 38% drop** |
| Syntax / parse error | 6 (10.7%) | 7 (12.5%) | 4 (7.1%) | **3 (5.4%)** |
| Unsupported / hallucinated function | 12 (21.4%) | 13 (23.2%) | **2 (3.6%)** | **4 (7.1%)** |
| Runtime Excel error (`#N/A`, `#VALUE!`) | 2 (3.6%) | 1 (1.8%) | 3 (5.4%) | 6 (10.7%) |
| *Pattern split: Standard trained single-formula grammar (`N = 37`)* | *6/37 (16.2%)* | *5/37 (13.5%)* | *11/37 (29.7%)* | ***14/37 (37.8%)*** |
| *Pattern split: Complex idioms (`N = 19`: 2D matrix, `$D$2:D2` running anchors, CSE arrays, wildcards, 3+ IFs)* | *0/19 (0.0%)* | *1/19 (5.3%)* | *1/19 (5.3%)* | ***3/19 (15.8%)*** |

### Quantization & Local CPU Benchmark (`v2` Full Ladder, Windows 11 i5-8365U 8 GB CPU-only)

\* *`test_real` (`N=80`) and `test_synthetic` (`N=500`) for `v2` are informed by v1 error analysis.*

| Quant | Size (MB) | Colab `val` (500) | Colab `test_real_v2` (50) | Colab `test_real` (80)\* | Colab `test_synthetic` (500)\* | Local Load | Local Peak RAM | Local Speed | Local 130-ex (`real`+`real_v2`) |
|---|---:|---|---|---|---|---:|---:|---:|---|
| `F16` *(ref)* | 3,287.7 | 99.8% | 88.0% | 93.8% | 98.8% | — | — | — | — |
| `Q8_0` | 1,749.5 | 99.8% | 86.0% | 93.8% | 98.6% | 5.93 s | 2,026.4 MB | 7.8 tok/s | 91.5% (119/130) |
| **`Q5_K_M` (Pareto knee)** | **1,199.6** | **99.6%** | **90.0%** | **93.8%** | **98.4%** | **2.64 s** | **1,476.5 MB** | **11.3 tok/s** | **90.8% (118/130)** |
| `Q4_K_M` | 1,056.1 | 97.4% | 90.0% | 88.8% | 95.4% | 4.60 s | 1,333.0 MB | 12.7 tok/s | 89.2% (116/130) |

### Same held-out prompt example (`real_v2_005`, `sales_retail_store`)

- **Prompt:** `Request: How many Brinport sales had Quantity of at least 15?` (with `sales_retail_store` schema `A..F`, rows `2..115`)
- **Base `Qwen3-1.7B` (0-shot):** `=SUMPRODUCT((E2:E115>=15)*(C2:C115="Brinport"))` → `unsupported_function`
- **Base `Qwen3-1.7B` (5-shot):** `=COUNTIF(E2:E115,">=15")` → executes to `48` (dropped branch filter; expected `16`)
- **FormulaLM `v3 Q5_K_M` (local Ollama):** `=COUNTIFS(C2:C115,"Brinport",E2:E115,">=15")` → executes to **`16`** (`= ground truth`)

### Honest failure & limitations

- **Concrete failures:** In `v2` (`real_v2_050`, shown in screenshot below), `Q5_K_M` picked `VLOOKUP` column `6` (`Item Count` → `11`) instead of `7` (`Order Total` → `533`). **`v3` fixes `real_v2_050` (`lookup` 5/5 = 100%)**, leaving 5 local `test_real_v2` errors (`AVERAGEIF` vs `AVERAGEIFS` on `real_v2_025`/`035`, abbreviated `"<>C"` vs `"<>Sec C"` on `real_v2_034`, missing space in `CONCAT` on `real_v2_018`, quoted `"0"` on `real_v2_016`) plus `8/56` circular references on `SpreadsheetBench`.
- **Scope limits:** Excel dialect only, 36 non-volatile single-sheet functions (`<= 96` tokens), synthetic training data only, and small `N = 50` non-independent held-out set.

![Held-out win vs saved base failures](screenshots/demo_win.png)
![Honest VLOOKUP off-by-one failure caught by execution](screenshots/demo_honest_failure.png)
![Custom uploaded CSV verified locally](screenshots/demo_custom_headers.png)

## What we learned

- **Data-centric iteration beat hyperparameter tweaking:** `v1 → v2` stopped Epoch-2 overfitting (`val_loss` `0.004240 → 0.003975`), while `v2 → v3` targeted the exact failure modes revealed by our `SpreadsheetBench` taxonomy — adding `3,500` zero-leakage synthetic real-workbook-style rows lifted `SpreadsheetBench` from `21.4%` (`p = 0.146`) to **`30.4%` (`p = 0.0074`, significant at `p < 0.01`)** and `test_real_v2` local CPU from `86.0%` to **`90.0%` (`94.0%` FP16)** while cutting circular self-references by **38%**.
- **Quantization choice matters on formulas:** `Q4_K_M` dropped `2.4–5.0 pp` vs `F16` (`-2.4 pp` val, `-3.4 pp` synthetic, `-5.0 pp` `test_real`), and paired exact McNemar tests confirm `Q5_K_M > Q4_K_M` (`val` `N=500`: `11/0` wins, `p = 0.0010`; `test_synthetic` `N=500`: `18/3` wins, `p = 0.0015`) for only `+143.5 MB`.
- **What remains hard:** Even with `v3`'s leap to `37.8%` on standard trained patterns and `15.8%` on complex idioms in `SpreadsheetBench`, multi-table forum sheets with CSE boolean arrays (`0/2`) and deeply nested 3+ IFs (`0/2`) remain open challenges for a 1.7B model.

## Team

- **Abu Bakar** — [@abubakarp789](https://github.com/abubakarp789) (Hugging Face & ModelScope: `abubakar56`). Solo participant: conceived the project, defined scope and evaluation, ran all training/eval/quantization/local CPU benchmarks, published the models, and reviewed and approved all code, synthetic data, test sets, and results. An AI coding assistant (Google Antigravity) was used under his direction to help write code, synthetic templates/sheets, and draft test requests.
- **Credits:** Qwen Team (`Qwen/Qwen3-1.7B`), Unsloth, Junaid Shaukat & Qwen Pakistan ([`junaiddshaukat/finetune-anywhere`](https://github.com/junaiddshaukat/finetune-anywhere)), `llama.cpp`, Ollama, `formulas`, and Gradio. Code & synthetic data: `MIT`; model adapters & GGUF weights: `Apache-2.0`.
