# Sentinel Lite — Local AI for Security Incident Triage

## What it does

Sentinel Lite turns plain-language security incident reports into structured JSON for preliminary, defensive triage. It records the incident category, severity, reported assets and impact, missing information, suggested defensive actions and whether escalation is indicated. It runs locally through Ollama; a human analyst remains responsible for decisions. It does not execute actions against systems.

## Why we built it

Incident reports are often incomplete and inconsistent. A small, local language model can help analysts organize reports without sending potentially sensitive incident data to an external inference service. Fine-tuning targets a consistent output schema rather than general-purpose conversation.

## Dataset

Sentinel Lite Dataset v1.0 consists of 340 custom synthetic examples spanning seven incident categories and 180 scenario families.

| Split | Examples | Longest example (tokens) |
| --- | ---: | ---: |
| Training | 240 | 497 |
| Validation | 40 | 474 |
| Evaluation | 60 | 489 |

The dataset statistics report 340 unique normalized prompts, successful JSON schema validation and no detected high-overlap pairs across splits. The saved Colab notebook also shows successful token-length checks and loading of all three splits. The evaluation split is excluded from the trainer. The dataset is not currently linked publicly; a separate dataset license has not been established in this submission.

## Training

- Base model: Qwen/Qwen3-1.7B.
- Method: QLoRA with Unsloth in Google Colab, using a Tesla T4 (14.56 GiB reported VRAM).
- Saved final checkpoint: checkpoint-180.
- Export: GGUF, Q4_K_M, approximately 1.1 GB.
- The training notebook uses a four-bit base and a separate validation split. The saved notebook identifies the full 240/40/60 dataset.
- The checkpoint count is consistent with three epochs, microbatch size one and gradient accumulation of four. Exact base weights revision and measured duration for the full training run have not been independently recovered.
- The checkpoint reload log reports Unsloth 2026.11.12 and Transformers 4.57.6; these describe the export/reload environment rather than necessarily the original training environment.

## Run it locally

Model artifact: [Sentinel Lite GGUF on Hugging Face](https://huggingface.co/MansoorAhmadJan/Sentinel-Lite-Qwen3-1.7B-GGUF).

Download the GGUF from the model repository's Files and versions tab. Save it as `sentinel-lite-final.gguf`. In the same directory, create a text file named `Modelfile` containing:

```text
FROM ./sentinel-lite-final.gguf
SYSTEM """You are a defensive incident triage assistant. Return one JSON object with category, severity, affected_assets, incident_summary, observed_impact, missing_information, recommended_actions and escalation_required. Use only reported facts, preserve uncertainty, and suggest only human-reviewed defensive next steps. Do not execute actions."""
PARAMETER temperature 0
```

Then run:

```powershell
ollama create sentinel-lite -f Modelfile
ollama run sentinel-lite
```

The locally tested configuration was Sentinel Lite v2, which uses a more detailed custom system prompt and deterministic sampling. The minimal Modelfile above is a starting configuration, not an exact reproduction of all v2 rules. Local testing was performed on Windows 11 with an NVIDIA Quadro RTX 3000 (6 GB VRAM). Context length and peak inference memory were not separately benchmarked.

## Before and after

Actual local comparison using the same fictional prompt on November 28, 2026:

> An employee received an email impersonating the HR department and requesting their password. The employee did not respond or click any links.

The standard `qwen3:1.7b` Ollama model correctly recognized phishing but produced a lengthy narrative, including speculation about whether the message might have been a training exercise. The exact final answer is included in model.yaml.

Sentinel Lite v2 returned:

```json
{"category": "phishing", "severity": "low", "affected_assets": ["employee email"], "incident_summary": "HR impersonation with unsuccessful password request.", "observed_impact": "No response or link interaction reported.", "missing_information": ["employee contact", "requested items"], "recommended_actions": ["Document the near miss", "Notify security if concern persists"], "escalation_required": false}
```

This demonstrates the intended structured output format and a severity assessment. It is an end-to-end comparison of two runtime configurations, not a controlled fine-tuning ablation: the system prompts and quantization may differ. The example has not been verified as disjoint from the training dataset. One limitation is that "requested items" was marked missing even though the report already mentions a password. The suggested actions also need human review. No aggregate accuracy improvement is claimed from this example alone.

## What we learned

A compact local model can organize incident reports into JSON without a cloud inference dependency. Explicit instructions about evidence and uncertainty matter. Structured responses still need validation and human review, particularly when assessing severity or missing information.

## Team

- Mansoor Ahmad Jan — [GitHub](https://github.com/MansoorAhmadJan)

Thanks to Qwen Pakistan, the finetune-anywhere project, Qwen, Unsloth, Google Colab and Ollama.

Public demo post: [Sentinel Lite demonstration on LinkedIn](https://www.linkedin.com/feed/update/urn:li:activity:7532471678979858432/).
