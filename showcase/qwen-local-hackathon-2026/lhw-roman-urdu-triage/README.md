# Qwen3-ASR-1.7B — Roman Urdu Clinical Triage (Pakistan LHW Edition)

- **Demo Video:** https://lnkd.in/p/dsxervim)
- **Hugging Face Model:** [ahsanSiddiqui/qwen3-asr-1.7b-roman-urdu-lhw](https://huggingface.co/ahsanSiddiqui/qwen3-asr-1.7b-roman-urdu-lhw)

Fine-tuned **Qwen/Qwen3-ASR-1.7B** (LoRA merged FP16) adapted for **Pakistani Roman Urdu** voice transcription in rural Maternal, Newborn, and Child Health (MNCH) field visits by Lady Health Workers (LHWs).

## Problem Solved
Out-of-the-box `Qwen3-ASR-1.7B` defaults to **Devanagari (Hindi) script** for Urdu speech, breaking downstream Roman Urdu clinical triage pipelines and local health worker workflows in Pakistan. Fine-tuning with LoRA on `google/fleurs` (`ur_pk` converted to clean Roman Urdu) + domain-specific LHW clinical recordings shifts output directly to **Latin Roman Urdu** with high phonetic accuracy.

## Benchmark Results (Before vs. After)

| Metric | Base `Qwen3-ASR-1.7B` | Fine-Tuned (`ahsanSiddiqui/qwen3-asr-1.7b-roman-urdu-lhw`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Output Script** | Devanagari (Hindi) | **Roman Urdu (Latin)** | Script Aligned |
| **Character Error Rate (CER)** | 85.29% | **14.47%** | **-70.82% (70.82 pts drop)** |
| **Word Error Rate (WER)** | 99.60% | **35.25%** | **-64.35% (64.35 pts drop)** |

## Two-Stage Offline Clinical Triage Pipeline
1. **Stage 1 (ASR):** `ahsanSiddiqui/qwen3-asr-1.7b-roman-urdu-lhw` converts LHW Roman Urdu voice notes into phonetic Roman Urdu text.
2. **Stage 2 (Triage):** `Qwen/Qwen2.5-3B-Instruct` classifies transcripts under Pakistan LHW MNCH protocols into **RED** (Immediate Hospital Referral), **YELLOW** (BHU/RHC within 24h), or **GREEN** (Routine Home Care).

### Sample End-to-End Inference
- **Audio (`lhw_09.wav`):** *"Delivery ko teen din hue hain, abhi tez bukhar aur badbudar pani aa raha hai."*
- **ASR Output:** `"Dlirwi ko teen din hwye hain, abhi tez bukhar aur bdbdar pani aa raha hai."`
- **Triage Output:** `RED` — Postpartum high fever + foul discharge (Puerperal Sepsis warning sign).
