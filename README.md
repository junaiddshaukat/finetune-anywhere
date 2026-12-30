# Qwen Accountant Mini

Qwen Accountant Mini turns a short English transaction into a double-entry journal draft in JSON. It can also ask a follow-up question when information is missing. The aim is to help someone draft routine entries for review.

## Dataset

We generated 1,040 synthetic transactions using deterministic accounting rules. The dataset is CC0-1.0. We split it by wording family into 720 training, 160 validation, and 160 test examples. The data covers a fixed chart of accounts and includes ambiguous transactions.

## Training and export

We fine-tuned `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` using Hugging Face Transformers Trainer and PEFT on a Kaggle Tesla T4. We used LoRA rank 16, alpha 32, batch size 2, gradient accumulation 4, learning rate 0.0002, maximum sequence length 512, and seed 42. Two epochs took about 336 seconds according to Trainer.

The run used PyTorch 2.11.0+cu130, Transformers 4.53.3, PEFT 0.16.0, and Accelerate 1.8.1. The adapter reproduced all three saved verification outputs in a fresh Kaggle session. We then merged it into the base model and exported a Q4_K_M GGUF.

## Run it locally

The quantized model runs in Ollama on Windows. We tested the GGUF on a Windows PC with a GTX 1060 6GB and verified a CPU inference run. The model file is about 397 MB.

With Ollama running, paste these commands into PowerShell:

```powershell
curl.exe -fL "https://huggingface.co/abdulla6h77/qwen-accountant-mini/resolve/main/Qwen-Accountant-Mini-Q4_K_M.gguf" -o Qwen-Accountant-Mini-Q4_K_M.gguf

@'
FROM ./Qwen-Accountant-Mini-Q4_K_M.gguf
SYSTEM """Convert one transaction into a journal under accrual accounting. Use only these accounts: Cash, Accounts Receivable, Inventory, Equipment, Accounts Payable, Loan Payable, Owner Capital, Sales Revenue, Cost of Goods Sold, Office Supplies Expense, Utilities Expense, Rent Expense, Interest Expense. Currency must be explicit (USD, PKR, EUR, GBP); $ means USD. Cash includes bank payments. Office supplies are expensed. Use perpetual inventory; record cost of goods sold only for goods sold with a stated inventory cost. Do not infer an unspecified payment method or invent amounts. Return only JSON: {"status":"complete","currency":"USD","entries":[{"account":"Cash","debit":100,"credit":0},{"account":"Sales Revenue","debit":0,"credit":100}]}. Use numeric amounts, one posting per account, and zeros on the unused side. If essential information is missing, return only {"status":"needs_clarification","question":"short question"}."""
PARAMETER temperature 0
PARAMETER num_ctx 2048
PARAMETER num_predict 160
'@ | Set-Content -Encoding ascii Modelfile

ollama create qwen-accountant-mini -f Modelfile
ollama run qwen-accountant-mini --think=false "Paid USD 75 cash for office supplies."
```

The expected journal debits Office Supplies Expense and credits Cash, both for USD 75.

## Before and after

Held-out input: “Our office stationery cost EUR 6,084.91 and was settled in cash immediately.”

The base model returned this JSON inside a Markdown code block:

```json
{
  "status": "complete",
  "currency": "USD",
  "entries": [
    {"account": "Cash", "debit": 6084.91, "credit": 0},
    {"account": "Accounts Receivable", "debit": 0, "credit": 0}
  ]
}
```

The fine-tuned model returned:

```json
{"status":"complete","currency":"EUR","entries":[{"account":"Office Supplies Expense","debit":6084.91,"credit":0},{"account":"Cash","debit":0,"credit":6084.91}]}
```

On the same 160 held-out synthetic examples, valid JSON improved from 17/160 to 160/160. Fully correct journals improved from 0/128 to 89/128 on transactions with enough information. Correctness required matching the accounts, debit and credit amounts, and currency. The tuned model asked for clarification in 18 of 32 ambiguous cases and attempted to post entries for the other 14. These scores come from the Kaggle adapter evaluation. The local GGUF was checked separately with a live example.

## Team

[Abdullah](https://github.com/Abdulla6h77). Built with Qwen3, Hugging Face Transformers, PEFT, llama.cpp, and Ollama.
