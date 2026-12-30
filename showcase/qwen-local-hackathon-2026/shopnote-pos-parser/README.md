# ShopNote: POS transaction parser for Pakistani shops

ShopNote fine-tunes Qwen3-1.7B to turn short English, Urdu-script, and Roman Urdu shop notes into structured POS transaction JSON. It focuses on wholesale and inventory records: purchases, purchase orders, stock receipts, sales, expenses, returns, payments, and khata/credit status.

## Why this project

Many small Pakistani businesses record stock and payments in informal notes. This prototype explores converting those notes into a consistent record a POS or inventory system could consume. It is an extraction assistant; a person should review the JSON before posting it to accounts or stock.

## Data

The train, validation, and evaluation data is synthetic and written to resemble Pakistani wholesale and shopkeeping language. No real business ledgers or customer data were used. After duplicate-prompt removal, the notebook trained on 819 examples, validated on 99, and evaluated on 101. The raw v2 training CSV had 869 rows.

Dataset: [New Dataset Qwen on Kaggle](https://www.kaggle.com/datasets/harisabid200/new-dataset-qwen)

## Fine-tuning

- Base model: Qwen/Qwen3-1.7B
- Method: 4-bit NF4 QLoRA with PEFT; LoRA rank 16 and alpha 32
- Training: 3 epochs, batch size 1, gradient accumulation 8, learning rate 2e-4, maximum sequence length 1024
- Platform: Google Colab Tesla T4
- Measured peak allocated GPU memory: 3.21 GiB; reported training time: 2358.9 seconds
- Runtime reported by the notebook: Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 4.51.3, PEFT 0.15.2, bitsandbytes 0.48.0

The submitted model is the trained v2 adapter. Later v3 data additions were prepared but were not used to train this model.

## Results and limitations

On the 101 held-out evaluation notes, the notebook reported valid JSON for 101/101 and exact JSON matches for 97/101 (96.0%). In a separate same-15-note comparison, the base model produced valid JSON for 0/15 and exact matches for 0/15; v2 produced valid JSON for 15/15 and exact matches for 12/15. The base-model run was not completed across all 101 notes, so these two results should not be compared as if they cover the same evaluation size. These are results on small synthetic sets, not a measure of production reliability. Manual spot checks still found important errors, including an expense classified as a payment and guessed supplier names. Three owner-provided examples also failed exact match. Valid JSON can still describe the wrong transaction, so human review is required.

### Held-out before/after example

The attached Kaggle run log records this same prompt before training and again after training with local-only inference. The exact prompt string is absent from the supplied train, validation, and evaluation CSVs. The raw base output was cut off in the captured log, so it is shown as captured; it is incomplete JSON. The v2 output is the full captured JSON. This demonstrates improved JSON completion, while the model still labels an ambiguous inventory note as `unknown` without asking for clarification.

**Prompt:** `100 piece charma lace mix colours`

**Base model (captured before fine-tuning; raw log ends here):**

```text
{
 "transaction_type": "stock_receipt",
 "items": [
  {
   "product_name": "Charma Lace Mix Colors",
   "sku": null,
   "quantity": 100,
   "unit": "piece",
   "variant": null,
   "packaging_name": null,
   "pack_size": null,
   "pack_unit": null,
   "quoted_rate_pkr": null,
   "rate_basis_unit": null,
   "rate_type": null,
   "line_total_pkr": null
  }
 ],
 "total_pkr": null,
 "payment_method": null,
 "settlement_status": "unknown",
 "amount_paid_pkr": null,
 "outstanding_balance_pkr": null,
 "credit_terms": null,
 "counterparty": null,
 "counterparty_id": null,
 "counterparty_role": null,
 "transaction_date": null,
 "credit_due_date": null,
 "notes": "100 piece charma lace mix colours",
 [captured output ended here; incomplete JSON]
```

**Fine-tuned model (captured after training, local-only inference):**

```json
{"transaction_type":"unknown","items":[{"product_name":"Charma Lace Mix","sku":null,"quantity":100,"unit":"piece","variant":null,"packaging_name":null,"pack_size":null,"pack_unit":null,"quoted_rate_pkr":null,"rate_basis_unit":null,"rate_type":null,"line_total_pkr":null}],"total_pkr":null,"payment_method":null,"settlement_status":"unknown","amount_paid_pkr":null,"outstanding_balance_pkr":null,"credit_terms":null,"counterparty":null,"counterparty_id":null,"counterparty_role":"unknown","transaction_date":null,"notes":null,"credit_due_date":null,"needs_confirmation":false,"clarification_questions":[]}
```

## Run locally

The adapter is not a complete model. It needs the Qwen3-1.7B base model files alongside it. The notebook tested inference with the base model and adapter loaded from local disk while Hugging Face Hub offline mode was enabled. Downloading files and installing packages requires an initial internet connection; inference can run without internet once everything is present.

Use `run_pos_offline.py` with an `offline_bundle/base_model` and `offline_bundle/adapter` layout; see [`RUN_LOCAL.md`](RUN_LOCAL.md). [Watch the public ShopNote demo on LinkedIn](https://lnkd.in/p/dCgPpkbx). 

## Additional manual checks

Six owner-provided fine-tuned outputs from Colab Tesla T4 runs are recorded in [`MANUAL_TESTS.md`](MANUAL_TESTS.md). Their exact input strings are absent from the supplied CSVs, though semantically similar examples may exist. The examples show credit-sale and stock-receipt extraction, and also important mistakes: the model invented supplier names in two notes and classified an electricity bill as a supplier payment. These are fine-tuned-only smoke tests, not the required same-prompt base-versus-tuned held-out comparison.

## Model

[ShopNote POS Transaction Parser on Hugging Face](https://huggingface.co/harisabid200/shopnote-pos-transaction-parser)

This is a LoRA adapter and must be loaded on top of Qwen/Qwen3-1.7B.

## Project notebook

[Kaggle training and evaluation notebook](https://www.kaggle.com/code/harisabid200/qwen-pakistan-pos-transaction-finetuning)

## Demo

**Still required for hackathon submission:** Add a public demo video post on LinkedIn or X, tag M Junaid and Qwen Pakistan, include `#QwenLocalHackathon`, then put the post URL here and in `model.yaml`.

## Team

- [Haris Abid](https://github.com/harisabid200)
- [Muhammad Waqas](https://github.com/MuhammadWaqas3)
