# Pakistan Air Quality Advisor (Qwen3-1.7B, fine-tuned)

A small **local** language model that reads air-quality readings for a Pakistani city and answers in fixed JSON: an air-quality **category**, an **outdoor_activity** level, and short health advice in **Roman Urdu and English**.

Built for the **Qwen Local Hackathon 2026**.

- Model (LoRA adapter): https://huggingface.co/Javeria00987/pakistan-air-quality-advisor-qwen3-1.7b-lora
- Demo video: `[ADD LINK]`
- Author: Javeria Javaid

## The problem

Every winter, smog hits Pakistani cities (Lahore, Faisalabad, Multan and others). Most air-quality apps show numbers in English only, and many people do not know what "PM2.5 = 172" means for them. A small model that runs on a laptop can turn raw readings into plain advice in Roman Urdu without sending anything to a cloud service.

## What the model does

**Input** (readings for one city and hour):
```
City: Multan
Time: 2026-01-29 17:00
PM2.5: 172.8 ug/m3
PM10: 174.2 ug/m3
NO2: 67.4 ug/m3
...
```
**Output** (JSON, format as trained):
```json
{"category": "very_unhealthy", "outdoor_activity": "avoid",
 "advice_ur": "Hawa bohat kharab hai, bahar na niklein, ...",
 "advice_en": "Air is very unhealthy; avoid going outside, ..."}
```
Categories: `good`, `moderate`, `unhealthy_sensitive`, `unhealthy`, `very_unhealthy`, `hazardous`. `outdoor_activity`: `ok`, `limit`, `avoid`.

## Results

Evaluated on **66 held-out rows from the last 14 days of the dataset** (dates the model never saw in training). Same prompt and same test set for every column. "Base (plain)" uses the task instruction only. "Base (labels given)" adds the allowed label values to the prompt, so the base model has a fair chance.

| Metric | Base (plain) | Base (labels given) | **Fine-tuned** |
|---|---|---|---|
| Valid JSON | 23% | 89% | **100%** |
| Category accuracy | 0% | 15% | **89%** |
| Category within 1 level | 0% | 44% | **100%** |
| outdoor_activity correct | 0% | 20% | **94%** |
| Under-warning (warns less than needed; lower is better) | n/a* | 26% | **5%** |
| advice_ur looks like Roman Urdu | 0% | 0% | **100%** |
| advice_en looks like English | 20% | 85% | **100%** |
| Tokens per answer | 234 | 132 | **110** |

\* Under-warning is only counted on answers that contain a valid category, so it is not meaningful for the plain baseline.

What the plain base model did wrong (from the baseline run): invented categories such as "high", wrote Urdu in Arabic script instead of Roman Urdu, repeated one word until the token limit, wrapped JSON in code fences, and sometimes echoed the input instead of giving advice.

Metric definitions: *category accuracy* = predicted category equals the PM2.5-based label. *Under-warning* = predicted category is less severe than the label (the unsafe direction). *Roman Urdu / English* are simple word-list heuristics, not human judgement.

## How it was built

- **Base model:** Qwen3-1.7B (via Unsloth).
- **Method:** LoRA fine-tuning (r=16, alpha=32, all attention and MLP projections), 3 epochs, learning rate 2e-4, 392 training examples (packed into 120 sequences). Training loss went from 2.84 to about 0.22.
- **Hardware:** one free Google Colab T4 GPU; training took about 3.5 minutes.
- **Data:** hourly readings for 10 Pakistani cities, 6 Nov 2025 to 4 Feb 2026 (Kaggle dataset "Pakistan Air Quality & Weather (10 Cities)", data from the Open-Meteo API). Dataset page and license: `[ADD LINK AND LICENSE FROM THE KAGGLE DATASET PAGE]`.
- **Labels:** category comes from PM2.5 using the **US EPA 2024 AQI breakpoints** (Good 0-9.0, Moderate 9.1-35.4, Unhealthy for Sensitive Groups 35.5-55.4, Unhealthy 55.5-125.4, Very Unhealthy 125.5-225.4, Hazardous 225.5+). The breakpoints are applied to hourly values as an approximation (EPA defines AQI on 24-hour averages).
- **Split:** training rows come from earlier dates only; the test set is the last 14 days. Training rows were balanced across categories and cities.
- **Advice text:** written by the author with AI assistance as templates (three variants per category, plus extra sentences when PM10, ozone or NO2 are high), then sampled into the training data. See `make_dataset_air.py`.

## Run it locally

With Ollama (after downloading the GGUF file `[ADD LINK IF UPLOADED]`):
```
# Modelfile
FROM ./pakistan-air-advisor-q4_k_m.gguf

ollama create air-advisor -f Modelfile
ollama run air-advisor
```
Or load the LoRA adapter on top of `Qwen/Qwen3-1.7B` with `transformers` + `peft`.

## Limitations (please read)

- **Not medical advice.** The advice is general public-health guidance (stay indoors, wear a mask, see a doctor if breathing is difficult). It is not a diagnosis.
- **The category is a rule applied to PM2.5.** The model learned to reproduce that rule and write the advice; it does not "understand" air chemistry. In this setup the fine-tuned model is a compact way to turn readings into bilingual advice, not a better air-quality predictor.
- **Wording is template-like.** The advice text was generated from templates, so the model's sentences closely follow them.
- **Small test set.** 66 rows; the `hazardous` category had only 21 rows in the test period, so its numbers are the least reliable. About 11% of categories were wrong, all within one level of the label (likely near breakpoints).
- **Data limits.** Only about 3 months of winter data. Open-Meteo values are model-based estimates, not ground sensor readings, and the model has not seen summer conditions.
- **Heuristic language checks.** The Roman Urdu / English scores use word lists; a native speaker review is still recommended.

## Files

- `make_dataset_air.py` builds the train/test files from the CSV.
- `finetune_air_colab.py` contains the Colab cells for baseline, training and evaluation.
- `results/` holds the raw model outputs from the baseline and fine-tuned runs.

## Credits

Qwen3 by the Qwen team (Alibaba Cloud); Unsloth and TRL for training; Open-Meteo for air-quality data; Kaggle dataset author `[ADD NAME]`; EPA for the AQI breakpoints.
