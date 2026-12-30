# Qwen 3.5 (4B) — ASD-STE100 Simplified Technical English Maintenance Assistant

Offline aerospace and industrial maintenance assistant fine-tuned on `unsloth/Qwen3.5-4B` to answer technician queries strictly in **ASD-STE100 Issue 9 (Simplified Technical English)**.

## What it does

- **Target User:** Aerospace, aviation, and heavy industrial maintenance technicians working in air-gapped, hangar, or field environments without reliable cloud connectivity.
- **Task:** Answers procedural, troubleshooting, explanatory, and safety-control questions while strictly obeying ASD-STE100 Issue 9 writing rules.
- **Output:** Structured, deterministic technical guidance that uses only approved general vocabulary, eliminates contractions, formats procedures as numbered active-voice imperative steps, caps sentence length at **20 words** (procedural/diagnostic/safety) or **25 words** (descriptive), opens with `WARNING:` / `CAUTION:` headers for hazardous energy states, and refuses to invent equipment-specific limits or torque specs.

## Why we built it

In safety-critical maintenance, ambiguous language causes human error, and cloud LLMs are unusable in offline facilities. Base general-purpose models routinely violate ASD-STE100 even when prompted: they write passive multi-clause paragraphs, use unapproved verbs (*ensure*, *verify*, *utilize*, *commence*, *inspect*), include contractions, and hallucinate equipment tolerances when model-specific OEM data is omitted.

Fine-tuning a 4B parameter model with QLoRA embeds ASD-STE100 syntax, vocabulary constraints, and OEM-deferral discipline directly into the model weights, allowing a quantized `Q4_K_M` GGUF (~2.7 GB) to run fast and 100% locally on consumer laptops via Ollama.

## Dataset

- **Source & License:** Custom synthetic dataset generated via `generation_script.py` (`SEED = 1009`) and released under the MIT License in our project repository.
- **Example Count & Split:** `3,000` training rows (`train.jsonl`) plus a held-out validation split (`val.jsonl`, `<VAL_ROW_COUNT>` rows) balanced evenly across **8 engineering domains** (375 train rows each) and **4 question types** (Procedures, Troubleshooting, Explanations, Safety Controls).
- **Review Process:** Every generated sample was programmatically validated by regex/word-count gates enforcing zero banned general terms, zero contractions, and strict $\le 20/25$-word sentence limits, followed by manual spot-checking of held-out samples.
- **Data Link:** `https://github.com/<huzaifa-github-username>/qwen3.5-4b-ste100`

## Training

- **Tool & Platform:** Unsloth + Hugging Face TRL (`SFTTrainer` with `train_on_responses_only` loss masking) on Google Colab.
- **Base Model Revision:** `unsloth/Qwen3.5-4B` (4-bit NF4 base weights, `float32` compute precision for Gated DeltaNet numerical stability on Tesla T4).
- **Method & Hyperparameters:** QLoRA (`r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, `bias = "none"`) attached to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` (`21,233,664` trainable parameters / `0.47%`); `max_seq_length = 1024`; `per_device_train_batch_size = 2`; `gradient_accumulation_steps = 4` (effective batch size `8`); `learning_rate = 2e-4` with cosine schedule and `15` warmup steps; `optim = "adamw_8bit"`; `weight_decay = 0.01`; `num_train_epochs = 2` (`750` steps).
- **Software Versions:** Unsloth `2026.11.12`, Transformers `5.2.0`, TRL `0.22.2`, PyTorch `2.8.0+cu128`, Triton `3.4.0`, Xformers `0.0.32.post2`.
- **Hardware & Duration:** Free-tier NVIDIA Tesla T4 (15 GB VRAM); `<MEASURED_DURATION>` minutes total training time (loss converged from `2.518` at step 10 to `<FINAL_LOSS>` at step 750).

## Run it locally

1. **Download the public GGUF artifact and Modelfile:**
   ```bash
   huggingface-cli download huzaifaxahmed/qwen3.5-4b-ste100-gguf unsloth.Q4_K_M.gguf --local-dir .
   curl -O [https://raw.githubusercontent.com/](https://raw.githubusercontent.com/)huzaifaxahmed/qwen3.5-4b-ste100/main/Modelfile
