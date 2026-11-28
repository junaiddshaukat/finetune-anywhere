# Qwen Sindhi — Offline Roman to Perso-Arabic Sindhi Transliterator

**Team:** Shakeel Ahmed (`@shakeel143`) & Tooba Ali (`@ToobaAli12`)  
**Model:** [shakeel143/qwen3-1.7b-sindhi-transliteration](https://huggingface.co/shakeel143/qwen3-1.7b-sindhi-transliteration)  
**Dataset:** [fahadqazi/sindhi-parallel-scripts](https://huggingface.co/datasets/fahadqazi/sindhi-parallel-scripts) (CC BY 4.0, created by Fahad Maqsood Qazi)  
**Demo:** https://lnkd.in/p/dTdm_sYM

## Problem
Millions of Sindhi speakers type daily in unstandardized Roman script, while formal publishing, education, and accessibility require **Perso-Arabic Sindhi script** (`ڳ`, `ڏ`, `ڇ`, `ڻ`, `ڙ`, `ڀ`, `ڄ`, `ڊ`). Out of the box, small general-purpose LLMs collapse into repetition loops, Urdu/Arabic substitutions, or raw Latin leakage on Roman Sindhi.

## Training Setup
- **Base model:** `Qwen/Qwen3-1.7B` (non-thinking mode)
- **Method:** QLoRA (`r=32`, `lora_alpha=64`, `train_on_responses_only`) via **Unsloth** on Kaggle Tesla T4 (`4.69 GiB` peak VRAM, `585.96s`)
- **Data:** 2,000 train / 100 valid / 100 held-out eval pairs (`roman` → `persoarabic`), length-stratified and deduplicated across splits
- **Export:** Merged & quantized to `Qwen3-1.7B.Q4_K_M.gguf` (`1.11 GB`)
- **Local Runtime:** Ollama + offline browser UI running at **12.81 tokens/sec** on a Windows Intel Core i5 (8 GB RAM, CPU-only) laptop with Wi-Fi turned off.

## Results (100 Unseen Test Examples)

| Model | CER (↓) | Char Accuracy (↑) | WER (↓) | Word Accuracy (↑) | Exact Match (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3-1.7B` | 168.77% | -68.77% | 223.11% | -123.11% | 0 / 100 (0.0%) |
| **Fine-tuned `Qwen3-1.7B` (LoRA)** | **4.90%** | **95.10%** | **14.32%** | **85.68%** | **16 / 100 (16.0%)** |

### Real Before / After Sample
- **Prompt:** `chaari sat buree buree chah hik pinakod waare ilaaiqe men ko b ee es aaee see markaz cho kon aahe`
- **Reference:** `چار ست ٻڙي ٻڙي ڇھ هِڪ پنڪوڊ واري علائقا ۾ ڪو به ئي ايس آئي سي مرڪز ڇو ڪون آھي`
- **Base Output:** `چااري سات بورې بورې شاه هيك پنکود واارې ايلاىق مين كو ب ee اس اس اس مين كون آهې see ماركاز شو كون آهې`
- **Fine-tuned Output:** `چار ست ٻڙي ٻڙي ڇھ هِڪ پنڪوڊ واري علائقا ۾ ڪو به ئي ايس آئي سي مرڪز ڇو ڪون آھي` (Exact match)

### Honest Limitations (What Still Fails)
- Occasional retroflex/implosive consonant confusions on unseen proper nouns or ambiguous Roman spellings (e.g., `ڊ` vs `ڏ`, `ر` vs `ڙ`, `ز` vs `ذ`).
- Rare English loanwords with non-standard Roman spelling can drift (e.g., `pheedabaik` → `پهيبائڪ` instead of `فيڊبيڪ`).

## Run Locally (Windows CPU-Only, Core i5, 8 GB RAM)
```bash


curl -L -o Qwen3-1.7B.Q4_K_M.gguf "https://huggingface.co/shakeel143/qwen3-1.7b-sindhi-transliteration/resolve/main/Qwen3-1.7B.Q4_K_M.gguf"


Create Modelfile:
FROM ./Qwen3-1.7B.Q4_K_M.gguf
PARAMETER temperature 0
SYSTEM "Transliterate the following Roman Sindhi text into Perso-Arabic Sindhi script. Output only the Perso-Arabic Sindhi text."

Run offline:
ollama create qwen-sindhi -f Modelfile
ollama run qwen-sindhi
