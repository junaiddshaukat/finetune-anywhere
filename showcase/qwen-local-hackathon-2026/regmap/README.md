# RegMap: regulatory circular → obligations → your controls

## What it does

RegMap is a fine-tuned Qwen3-1.7B that does the first pass of regulatory change management for a bank compliance team, fully offline. Its input is a regulatory circular plus the bank's own control library. Its output is JSON listing every **binding obligation** in the circular, each with:

- `ref`, the paragraph label, and `quote`, the exact source words (checked against the text, so reviewers can trace every line)
- `obligation` in plain English, plus `type` (must / must_not / report / notify / maintain), `deadline` and `category` (12 GRC categories)
- `control`: the id of the control in *your* library that covers it, or `GAP` if none does. A control with a weaker threshold, frequency or scope counts as a GAP.

Background paragraphs, definitions and soft guidance ("banks are encouraged to…") are ignored.

## Why we built it

I build GRC software for banks. Each time a regulator issues a circular, someone in compliance reads it line by line, lists the new requirements and checks each one against the control library. For a large circular that takes weeks. Most banks in Pakistan and the region can't paste circulars together with their internal control library into a cloud LLM, because of data-residency and confidentiality rules. So the model has to run on the bank's own hardware, and it has to be small.

A small base model isn't good enough out of the box (see below). It ignores the output schema, skips the control mapping, extracts the bank's own controls as if they were obligations, or reasons until it runs out of tokens without answering. Fine-tuning teaches it the schema, the binding-vs-soft distinction and conservative GAP detection.

## Dataset

[syedkhizarrayaz/regmap-obligations](https://huggingface.co/datasets/syedkhizarrayaz/regmap-obligations), MIT.

- **180 original synthetic examples: 140 train, 10 validation, 30 held-out eval.** Each example is a fictional circular from a generic regulator ("Central Bank", "Securities Commission", "Financial Intelligence Unit"…), 150–380 words with 3–7 numbered paragraphs, plus a 5–8 item control library, plus the gold JSON. No real circular text and no bank or customer data.
- **Coverage:** AML/CFT, KYC/CDD, cyber/IT, data protection, outsourcing, BCP, consumer protection, market conduct, governance, regulatory reporting, capital/liquidity and operational risk. About 10% of examples have zero obligations (soft guidance only) and about 35% contain a GAP. Many control libraries include near-miss distractors, e.g. a control with the wrong threshold or frequency.
- **Authoring and review:** examples were drafted with Claude to a written spec (`SPEC.md` in the dataset repo). Training batches were split by domain. The eval set was written separately, on different and harder sub-topics. A checker (`check_raw.py`) validates every example: each `quote` must be a verbatim substring of its circular, and ref, type, category and control id must be valid. The build script asserts that no circular text is shared between splits. I spot-read examples by hand. The labels are one author's judgement, and some type/category calls (e.g. `report` vs `notify`) are debatable.

## Training

| | |
|---|---|
| Base | `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache-2.0), non-thinking mode |
| Method | LoRA r=16, alpha=32, dropout 0, all linear projections (q,k,v,o,gate,up,down); loss on assistant tokens only |
| Hyperparameters | lr 2e-4 cosine with 6% warmup, 3 epochs, batch 1 × grad-accum 4 = 105 optimizer steps, max length 2048, seed 42 |
| Tooling | plain PyTorch loop + transformers 4.57.6 + peft 0.22.0, fp32 weights with fp16 autocast, gradient checkpointing |
| Platform | Google Colab, **NVIDIA L4**: **244 s** training, 10.3 GB peak GPU memory |
| Loss | validation loss 0.929 → 0.119 (step 75 was best at 0.116) |
| Export | merged into fp16, then `convert_hf_to_gguf.py` and `llama-quantize` → **Q4_K_M (1.1 GB)**; Q8_0 (1.8 GB) also published |

Notebook: [`code/notebooks/regmap_colab.ipynb`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/tree/main/code/notebooks). Open it in Colab, choose a GPU runtime and run all. Run evidence is in [`run_evidence.json`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/blob/main/run_evidence.json).

(I first tried LoRA on my laptop CPU, an i5-1235U. It ran at about 2 minutes per example, roughly 7 hours for 1.5 epochs, so I moved training to Colab. Only training needed a GPU; everything else runs on the laptop.)

## Run it locally

Tested on: **Windows 11 laptop, Intel Core i5-1235U (10 cores), 16 GB RAM, no discrete GPU (Intel UHD), Ollama 0.40.16, CPU only.**

```bash
pip install -U huggingface_hub
hf download syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF regmap-qwen3-1.7b-q4_k_m.gguf Modelfile --local-dir regmap
cd regmap
ollama create regmap -f Modelfile
```

The `Modelfile` sets the Qwen3 chat template in non-thinking mode (empty `<think></think>`), temperature 0 and a 4096-token context. Q4_K_M needs about 1.5 GB of RAM. Call it with the system prompt and user format from [`code/scripts/common.py`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/blob/main/code/scripts/common.py):

```text
CONTROL LIBRARY:
C1: <control text>
...

CIRCULAR:
<circular text>
```

The demo UI is `code/app.py`. Run `pip install streamlit requests`, then `streamlit run app.py`. It shows the obligations table, flags any quote that isn't found in the source, counts GAPs and exports JSON.

## Before and after

Evaluation on the 30 held-out circulars is finishing on the laptop. The full base-vs-fine-tuned table (obligation precision/recall/F1, verbatim-quote rate, control-mapping accuracy, GAPs caught, valid JSON, speed) will be added to this PR shortly. The real outputs for held-out example `ev-001` from both models are in `model.yaml` under `before_after`.

## What we learned

- Training on a laptop CPU was not practical: about 2 minutes per example for a 1.7B LoRA. The same job took 4 minutes on a Colab L4.
- Ollama 0.40 runs its own Qwen3 thinking parser even with a custom non-thinking template, and moved most of the answer into a hidden `thinking` field. My first eval run was corrupted by this and was thrown away. Send `"think": false` (or use `ollama run --think=false`).
- More findings will be added with the final results.

## Team

- Syed Khizar Rayaz ([@syedkhizarrayaz](https://github.com/syedkhizarrayaz))

Credits: Qwen team (Qwen3-1.7B, Apache-2.0), [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) for the event structure, llama.cpp for GGUF conversion and quantization, Ollama for local inference, Hugging Face transformers/peft, Google Colab for the GPU, and Claude (Anthropic) for help drafting the synthetic dataset and code.
