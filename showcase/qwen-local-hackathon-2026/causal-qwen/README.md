# Causal Reasoning with Qwen3 1.7B

## What it does

Given a causal question, the model answers **yes** or **no**. For example, ice cream sales and drowning both rise in summer: that does not mean ice cream causes drowning. Hot weather drives both. The useful question is not "do these two things happen together?" but "if we force A to change, does B change?" and "would B have happened if A had not?"

This entry fine-tunes Qwen3 1.7B on yes/no causal questions from two public datasets and compares it with the untuned base model on the same 100 held-out questions.

## Why we built it

Small models are fairly good at spotting correlation and much weaker at causal questions. Fine-tuning on explicitly causal yes/no data is a cheap way to test whether that gap can be narrowed without a larger model. The task is narrow on purpose: one short answer per question, so a result is easy to check.

## Dataset

Two public datasets are combined:

- **CLadder**, split `full_v1.5_default` (`causalnlp/CLadder`)
- **Corr2Cause**, split `train` (`causalnlp/corr2cause`)

Corr2Cause is rebalanced before use: all positive rows (38,048) plus 40,000 shuffled negative rows (seed 42). Labels from both sources are normalised to `yes` / `no`.

The combined data is shuffled with seed 42. **100 rows are held out** — 50 from each source — and excluded from training by their exact prompt text. Of the remaining 88,033 rows, 7,500 are sampled; 300 go to validation. 20 training rows longer than 1,800 tokens are dropped (7,180 left), and Unsloth removes a further 394 rows with no supervised reply tokens, leaving **6,786 training examples and 288 validation examples**.

## Training

- **Base model:** `unsloth/Qwen3-1.7B`, loaded in 4-bit, max sequence length 1,024
- **Tool / platform:** Unsloth `FastModel` + TRL `SFTTrainer` on a Colab **T4 GPU**
- **Method:** LoRA (`r=16`, `lora_alpha=16`, `lora_dropout=0`, bias `none`, gradient checkpointing `unsloth`)
- **Loss:** response tokens only, using `train_on_responses_only` with instruction part `<|im_start|>user\n` and response part `<|im_start|>assistant\n`
- **Optimisation:** 1 epoch, learning rate `2e-4`, cosine schedule, ~3% warmup, weight decay `0.01`, `adamw_8bit`, batch `2` × accumulation `8`, seed `3407`
- **System prompt:** "Answer causal reasoning questions. Give brief reasoning, then end with 'Answer: Yes' or 'Answer: No'."
- **Output:** LoRA adapter saved as `lora_causal` with `model.save_pretrained` / `tokenizer.save_pretrained`

Training ran for **43.3 minutes** on a Tesla T4 (14.563 GB VRAM), 425 steps over 6,786 examples. Mean training loss was **0.1216**; evaluation loss **0.0338** (perplexity on reply tokens **1.034**). 17,432,576 of 1,738,007,552 parameters were trainable (1.00%). Best checkpoint: `checkpoint-425`. Exact base revision was not recorded in the notebook output. An earlier WandB cell in the notebook mentions `Qwen3.5-0.8B`, which is not the model actually loaded (`unsloth/Qwen3-1.7B`).

## Run it locally

The local machine is a Ryzen 5 5650U with 16 GB RAM and an AMD Radeon RX Vega 7 integrated GPU. There is no CUDA device, so 4-bit `bitsandbytes` and Unsloth training are not available locally; inference runs on CPU with plain Transformers and PEFT. The 1.7B weights in 16-bit take roughly 3.4 GB, which fits comfortably in 16 GB RAM.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install "torch" "transformers" "peft" "accelerate"
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "unsloth/Qwen3-1.7B"          # use Qwen/Qwen3-1.7B if this repo's config causes issues
ADAPTER = "path/to/lora_causal"

tokenizer = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype="auto", device_map="cpu")
model = PeftModel.from_pretrained(base, ADAPTER).eval()

SYSTEM = ("Answer causal reasoning questions. Give brief reasoning, then end with "
          "'Answer: Yes' or 'Answer: No'.")

def answer(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt",
    )
    with torch.inference_mode():
        out = model.generate(input_ids=inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)

print(answer("Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships: Season has a direct effect on sprinkler and weather. Weather has a direct effect on ground. Sprinkler has a direct effect on ground. The overall probability of rainy season is 34%. The probability of dry season and wet ground is 23%. The probability of rainy season and wet ground is 17%. Is the chance of wet ground smaller when observing rainy season?"))
```

Import `torch` at the top of the Python block (`import torch`).

> TODO before submitting: run the commands above on the Ryzen machine, replace the placeholder question, and paste the real output. If you add an Unsloth GGUF export (`model.save_pretrained_gguf(..., quantization_method="q4_k_m")`), a q4_k_m GGUF is about 1 GB and can be run with llama.cpp or Ollama on this CPU — update `runtime` and `quantization` in `model.yaml` accordingly.

## Before and after

Both runs use the same 100 held-out rows (50 per source), the same system prompt, zero shots, greedy decoding and `max_new_tokens=200`. The base results come from `res_0shot.csv` and the fine-tuned results from `res_ft_0shot.csv`.

| Setup | Accuracy | Balanced accuracy | Invalid outputs |
| --- | --- | --- | --- |
| Base, 0-shot | 54% | 52.8% | 3 |
| Fine-tuned, 0-shot | **82%** | 82.5% | 0 |
| Base, 3-shot | 51% | 50.2% | 2 |
| Fine-tuned, 3-shot | **77%** | 76.6% | 0 |

All numbers are over the same 100 held-out rows (50 CLadder, 50 Corr2Cause). Fine-tuning adds **28 percentage points** zero-shot and **26 points** three-shot, and removes invalid outputs entirely. Per source:

| Setup | CLadder | Corr2Cause |
| --- | --- | --- |
| Base, 0-shot | 46% | 62% |
| Fine-tuned, 0-shot | 72% | 92% |
| Base, 3-shot | 46% | 56% |
| Fine-tuned, 3-shot | 64% | 90% |

Three few-shot examples *hurt* both models here. The base model is close to chance on CLadder, and the fine-tune is much stronger on Corr2Cause.

One real held-out example, copied from row 6 of both CSV files and `tests.json` (`cladder`, gold label `no`):

> Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships: Season has a direct effect on sprinkler and weather. Weather has a direct effect on ground. Sprinkler has a direct effect on ground. The overall probability of rainy season is 34%. The probability of dry season and wet ground is 23%. The probability of rainy season and wet ground is 17%. Is the chance of wet ground smaller when observing rainy season?

**Base output**

> The overall probability of rainy season is 34%, and the probability of wet ground is 23%. The probability of rainy season and wet ground is 17%. Since the probability of wet ground is 23% and the probability of rainy season and wet ground is 17%, the chance of wet ground is smaller when observing rainy season.
>
> Answer: Yes

**Fine-tuned output**

> Answer: No

The base model reasons about the wrong comparison and answers Yes; the fine-tuned model answers No, matching the gold label. The same three values are in `before_after` in `model.yaml`.

Known limitations: some generations parse as `invalid` because they do not end with `Answer: Yes` or `Answer: No`; prompts longer than 1,800 tokens were removed from training; the held-out questions have the same structure as the training questions, so nothing here measures generalisation to larger or differently-shaped causal diagrams.

One concrete failure from `res_ft_0shot.csv`: a CLadder question whose gold label is `yes` produces `Answer: No`. The model answers confidently but reverses the causal direction, which is exactly the failure mode this task targets. 18 of the 100 zero-shot answers are wrong.

## What we learned

Response-only loss masking kept training focused on the answer rather than the question text. Evaluating the base model **before** training mattered, because after training the same in-memory model has the adapter attached and can no longer serve as a clean baseline. Keeping a fixed held-out set with 50 rows from each source prevented one dataset from dominating the comparison.

> Adding three few-shot examples **hurt** both models: the base drops from 54% to 51%, the fine-tune from 82% to 77%. The extra context lengthens prompts to over 2,000 tokens and appears to distract more than it helps. The base model also produced outputs that could not be parsed as yes/no (3 zero-shot, 2 three-shot), while the fine-tuned model always ended with a parseable answer. What remains uncertain is whether the gain comes from causal reasoning or from learning the datasets' phrasing: both sources use templates, and no out-of-distribution test was run. A random causal-diagram generator and tests on larger or differently-shaped diagrams would answer that, but are not part of these results.

## Team

- **Muhammad Mudassir** — GitHub: [@10mudassir007](https://github.com/10mudassir007)

Thanks to Qwen for the base model, Unsloth and TRL for the training stack, and the CLadder and Corr2Cause teams for the datasets.

## Before opening the PR

1. The `demo_video` link in `model.yaml` points to the public demo post; fill any remaining `TODO` above.
2. The HF repo `https://huggingface.co/mudassir032/qwen3-1.7b-causal-lora` is public with a model card; replace its `XX.X%` placeholders and correct its held-out count and base ID.
3. Post the demo publicly on LinkedIn or X, tag **M Junaid** and **Qwen Pakistan**, use **#QwenLocalHackathon**, and put that post URL in `demo_video`.
4. Send `run-evidence.zip` (built from `res_0shot.csv` and `res_ft_0shot.csv`) to the maintainer if you want real examples added to the project README.
5. Keep the PR to this one folder. The submission deadline was 28 November 2026, 18:59 UTC, so a PR now will be labelled `late`.
