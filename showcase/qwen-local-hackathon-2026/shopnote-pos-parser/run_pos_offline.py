"""Run the local Qwen POS adapter without contacting Hugging Face Hub."""

import argparse
import json
import os
from pathlib import Path

# Set offline flags before importing Hugging Face libraries.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = """Extract one POS or wholesale transaction from the user's note, which may be English, Urdu script, or Roman Urdu. Return only one valid JSON object with exactly these keys: transaction_type, items, total_pkr, payment_method, settlement_status, amount_paid_pkr, outstanding_balance_pkr, credit_terms, counterparty, counterparty_id, counterparty_role, transaction_date, credit_due_date, notes, needs_confirmation, clarification_questions. transaction_type must be sale, purchase_order, stock_receipt, purchase, expense, return, payment, or unknown. settlement_status must be paid, partial, on_credit, unpaid, or unknown. Each items entry must have exactly: product_name, sku, quantity, unit, variant, packaging_name, pack_size, pack_unit, quoted_rate_pkr, rate_basis_unit, rate_type, line_total_pkr. Map aliases to the canonical product name used by the business; use null for SKU unless an exact catalog SKU is available. Use null for missing values and [] for no items. Do not guess details, infer transaction type when unstated, or calculate totals, line totals, or balances. Record a quoted rate with its basis and type (purchase_cost or selling_price); when unclear, use unknown/null and set needs_confirmation true. Preserve credit status, paid amount, outstanding amount, credit terms, and explicit due dates. Normalize Rs/PKR amounts to numbers. Use ISO YYYY-MM-DD only for an explicit unambiguous date. Set needs_confirmation true when an important field is ambiguous; otherwise false. Preserve relevant details in notes."""


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def main():
    parser = argparse.ArgumentParser(description="Offline Qwen POS transaction parser")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(__file__).resolve().parent / "offline_bundle",
        help="Folder containing base_model/ and adapter/",
    )
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()

    base_dir = args.bundle / "base_model"
    adapter_dir = args.bundle / "adapter"
    required = [base_dir / "config.json", adapter_dir / "adapter_config.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Bundle is incomplete; missing: " + ", ".join(missing))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading local model on {device} ({dtype})")
    print("No Hub downloads will be attempted.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(base_dir), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.to(device)
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    print("Ready. Enter a transaction note; type /exit to quit.\n")
    while True:
        try:
            note = input("Note> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not note:
            continue
        if note.casefold() in {"/exit", "exit", "quit"}:
            break

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": note},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        raw = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        parsed = parse_json(raw)
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else raw)
        if parsed is None:
            print("Warning: output was not parseable as a JSON object.")
        print()


if __name__ == "__main__":
    main()
