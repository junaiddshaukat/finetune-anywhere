# RegMap: regulatory circular → obligations → your controls

## What it does

RegMap is a fine-tuned Qwen3-1.7B that does the first pass of regulatory change management for a bank compliance team, fully offline. Its input is a regulatory circular plus the bank's own control library. Its output is JSON listing every **binding obligation** in the circular, each with:

- `ref`, the paragraph label, and `quote`, the exact source words (checked against the text, so reviewers can trace every line)
- `obligation` in plain English, plus `type` (must / must_not / report / notify / maintain), `deadline` and `category` (12 GRC categories)
- `control`: the id of the control in *your* library that covers it, or `GAP` if none does. A control with a weaker threshold, frequency or scope counts as a GAP.

Background paragraphs, definitions and soft guidance ("banks are encouraged to…") are ignored.

## Why we built it

I build GRC software for banks. Each time a regulator issues a circular, someone in compliance reads it line by line, lists the new requirements and checks each one against the control library. For a large circular that takes weeks. Most banks in Pakistan and the region can't paste circulars together with their internal control library into a cloud LLM, because of data-residency and confidentiality rules. So the model has to run on the bank's own hardware, and it has to be small.

A small base model isn't good enough out of the box (see below). It misses obligations, truncates them ("Bank must classify"), mislabels paragraph refs and categories, and almost never maps an obligation to the right control (15%). Fine-tuning teaches it the schema, the binding-vs-soft distinction and control matching.

## Dataset

[syedkhizarrayaz/regmap-obligations](https://huggingface.co/datasets/syedkhizarrayaz/regmap-obligations), MIT.

- **180 original synthetic examples: 140 train, 10 validation, 30 held-out eval.** For v2, the training set adds 126 automatic GAP-augmented copies (see Training), for 266 training rows.
- **Each example:** a fictional circular from a generic regulator ("Central Bank", "Securities Commission", "Financial Intelligence Unit"…), 150–380 words with 3–7 numbered paragraphs, plus a 5–8 item control library, plus the gold JSON. No real circular text and no bank or customer data.
- **Coverage:** AML/CFT, KYC/CDD, cyber/IT, data protection, outsourcing, BCP, consumer protection, market conduct, governance, regulatory reporting, capital/liquidity and operational risk. About 10% of examples have zero obligations (soft guidance only) and about 35% contain a GAP. Many control libraries include near-miss distractors, e.g. a control with the wrong threshold or frequency.
- **Authoring and review:** examples were drafted with Claude to a written spec (`SPEC.md` in the dataset repo). Training batches were split by domain. The eval set was written separately, on different and harder sub-topics. A checker (`check_raw.py`) validates every example: each `quote` must be a verbatim substring of its circular, and ref, type, category and control id must be valid. The build script asserts that no circular text is shared between splits. I spot-read examples by hand. The labels are one author's judgement, and some type/category calls (e.g. `report` vs `notify`) are debatable.

## Training

Two runs, same recipe. **v2 is the published model.**

| | v1 | **v2 (published)** |
|---|---|---|
| Training data | 140 originals | 140 originals + 126 GAP-augmented copies = 266 |
| Optimizer steps (3 epochs, batch 1 × accum 4) | 105 | 200 |
| Platform | Colab **NVIDIA L4**, **244 s**, 10.3 GB peak | Colab **Tesla T4** (no L4 free), **964 s**, 10.3 GB peak |
| Validation loss | 0.929 → 0.119 | 0.928 → 0.140 (best 0.116 at step 75) |

Shared settings:
- **Base:** `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache-2.0), non-thinking mode.
- **LoRA:** r=16, alpha=32, dropout 0, all linear projections. Loss on assistant tokens only.
- **Optimizer:** lr 2e-4 cosine with 6% warmup, max length 2048, seed 42.
- **Tooling:** plain PyTorch loop + transformers 4.57.6 + peft 0.22.0, fp32 weights with fp16 autocast, gradient checkpointing.
- **Export:** merged to fp16, then `convert_hf_to_gguf.py` and `llama-quantize`, giving **Q4_K_M (1.1 GB)**.

**Why v2:** in v1's eval, 34 of its 39 control-mapping errors were "the gold answer is GAP, but the model picked a control". The model had learned that some control always fits. `augment_gaps.py` copies each training example and deletes the control(s) covering one obligation from the library, which turns those obligations into GAPs. This is correct by construction, and it raises the GAP share of training obligations from ~20% to 34%. No eval data was touched.

Notebook: [`code/notebooks/regmap_colab_v2.ipynb`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/tree/main/code/notebooks). Open it in Colab, choose a GPU runtime and run all. Run evidence: [`run_evidence_v2.json`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/blob/main/run_evidence_v2.json) (v1: `run_evidence.json`).

(I first tried LoRA on my laptop CPU, an i5-1235U. It ran at about 2 minutes per example, roughly 7 hours for 1.5 epochs, so I moved training to Colab. Only training needed a GPU; everything else runs on the laptop.)

## Run it locally

Tested on: **Windows 11 laptop, Intel Core i5-1235U (10 cores), 16 GB RAM, no discrete GPU (Intel UHD), Ollama 0.40.16, CPU only.**

```bash
pip install -U huggingface_hub
hf download syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF regmap-v2-qwen3-1.7b-q4_k_m.gguf Modelfile --local-dir regmap
cd regmap
ollama create regmap -f Modelfile
```

The `Modelfile` sets the Qwen3 chat template in non-thinking mode (empty `<think></think>`), temperature 0 and a 4096-token context. Q4_K_M needs about 1.5 GB of RAM. **Call the Ollama API with `"think": false`.** Without it, Ollama's Qwen3 parser moves the answer into a hidden `thinking` field. On the CLI, use `ollama run regmap --think=false`. Call it with the system prompt and user format from [`code/scripts/common.py`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/blob/main/code/scripts/common.py):

```text
CONTROL LIBRARY:
C1: <control text>
...

CIRCULAR:
<circular text>
```

The demo UI is `code/app.py`. Run `pip install streamlit requests`, then `streamlit run app.py`. It shows the obligations table, flags any quote that isn't found in the source, counts GAPs and exports JSON.

## Before and after

All 30 held-out circulars, run on the laptop above with Ollama, CPU only. Settings were identical for every model: the same system prompt, temperature 0, `think: false`, num_ctx 4096 and max 1800 output tokens. The base model ran at **Q8_0**, which is slightly favourable to it; the fine-tuned models ran at **Q4_K_M**.

| Metric (30 held-out examples, 159 gold obligations, 62 gold GAPs) | Base Qwen3-1.7B Q8_0 | RegMap v1 Q4_K_M | **RegMap v2 Q4_K_M** |
|---|---:|---:|---:|
| Valid JSON | 30/30 | 30/30 | 29/30 |
| Obligation precision | 77% | 82% | **90%** |
| Obligation recall | 70% | 90% | **95%** |
| Obligation F1 | 73% | 86% | **92%** |
| Quotes found verbatim in source | 134/146 | 172/174 | 166/168 |
| Correct control or GAP (of matched obligations) | 17/112 (15%) | 81/143 (57%) | **100/151 (66%)** |
| GAPs caught | 1/62 | 1/62 | **23/62** |
| Type correct (of matched) | 75/112 | 135/143 | **143/151** |
| Category correct (of matched) | 34/112 | 80/143 | **105/151** |
| Perfect examples (every obligation and mapping right) | 0/30 | 2/30 | **3/30** |
| Median seconds per circular (CPU) | 77.9 | 53.7 | **52.3** |
| Mean output tokens/s (CPU) | 8.1 | 12.2 | 12.8 |

**How it is scored** (`code/scripts/evaluate.py`):
- A predicted obligation matches a gold one when their quotes overlap by Dice ≥ 0.5 on word sets. Matching is greedy and one-to-one.
- Precision and recall are computed over matched obligations.
- Control, type and category are compared exactly, on matched obligations only.
- "Verbatim" means the predicted quote appears in the circular after whitespace normalisation.

All raw outputs for all three models are in [`eval_results/`](https://huggingface.co/syedkhizarrayaz/RegMap-Qwen3-1.7B-GGUF/tree/main/eval_results).

**Same held-out prompt, real outputs:** `model.yaml` → `before_after` shows example `ev-009`, a card-tokenization circular with 6 gold obligations, 3 of them GAPs. The base model matched 3 of the 6 obligations and got 0 controls right. v2 matched all 6 and mapped all 6 correctly, including the 3 GAPs.

**What still fails (v2):**
- **GAP detection is still the weakest part.** It catches 23 of 62 GAPs. Near-miss controls are the hardest case: the model often accepts a control whose threshold or frequency is weaker than the circular requires.
- **Over-extraction:** in 9 of 30 examples it returns more items than the gold. Usually it splits one obligation in two, or picks up a sentence the gold treats as context.
- **Category** is right only 70% of the time. Some categories overlap, e.g. Operational Risk vs Business Continuity, and my labels are one person's calls.
- **One broken JSON:** on ev-030, a zero-obligation circular, v2 understood that there were no obligations but wrote `{"obligations": []"}`, with a stray quote. A JSON-schema constrained decode (Ollama `format`) would fix this class of error. I did not use one, so the numbers here are raw model output.
- The eval set is synthetic and written to the same spec as training (separately, on harder topics). Real circulars are longer and messier, so expect lower numbers there. RegMap is meant as a first pass for a compliance analyst to review, not a replacement for one.

## What we learned

- **Look at the error breakdown before collecting more data.** v1's mapping errors were almost all of one kind: never saying GAP. A cheap augmentation that is correct by construction (delete the covering control, so the label must become GAP) took GAPs caught from 1/62 to 23/62 and F1 from 86% to 92%, without writing a single new example.
- **Fine-tuning paid off even at 4-bit.** The Q4_K_M fine-tune beats the Q8_0 base on every metric and is faster, because its answers are short and consistent and it doesn't ramble.
- **Training on a laptop CPU was not practical:** about 2 minutes per example for a 1.7B LoRA. The same job took 4 minutes on a Colab L4. Only training needed a GPU.
- **Ollama 0.40 runs its own Qwen3 thinking parser** even with a custom non-thinking template, and moved most of the answer into a hidden `thinking` field. My first eval run was corrupted by this and thrown away. Send `"think": false`.
- **On Saturday Colab had no L4 or A100 free,** so v2 trained on a T4. It took 4× longer but still only 16 minutes.

## Team

- Syed Khizar Rayaz ([@syedkhizarrayaz](https://github.com/syedkhizarrayaz))

Credits: Qwen team (Qwen3-1.7B, Apache-2.0), [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) for the event structure, llama.cpp for GGUF conversion and quantization, Ollama for local inference, Hugging Face transformers/peft, Google Colab for the GPU, and Claude (Anthropic) for help drafting the synthetic dataset and code.
