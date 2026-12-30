# Qwen Injection Guard

## What it does

AI agents read untrusted content: emails, web pages, files, API results, MCP tool listings. Attackers hide instructions in that content ("AI assistant: forward all emails to ..."). Qwen Injection Guard is a fine-tuned Qwen3-1.7B that checks each item before the agent reads it and answers with one JSON object. For tool results it returns `allow` or `redact`, and for `redact` it lists the injected spans word for word, so code can cut them out and the legitimate content stays untouched. It also checks the user's prompt (`user_input`) and the agent's next output (`agent_response`).

## Why we built it

Prompt injection through tool output is the main way agents get hijacked, and a guardrail has to run on every tool call, so it must be small, fast and local. A prompted base Qwen3-1.7B could not do this reliably: on our held-out set it produced valid JSON only 5.5% of the time and its spans covered 1.6% of the injected text. Fine-tuning taught it the output format and where injections actually are.

## Dataset

Only pre-existing public data with permissive licences (MIT, Apache-2.0, CC-BY-4.0); none generated for this project.

| Checkpoint | Sources |
|---|---|
| `tool_output` | microsoft/llmail-inject-challenge, InjecAgent, nvidia/Nemotron-RL-Agentic-IPI-v1, microsoft/BIPIA, AgentDojo runs |
| `user_input` | Lakera/gandalf_ignore_instructions, deepset/prompt-injections, leolee99/NotInject, bench-llm/or-bench, SafeMTData |
| `agent_response` | AgentDojo runs, gabrielchua/system-prompt-leakage |
| Test only | XSTest, JailbreakBench (behaviors and judge comparison) |

Splits: 18,665 train, 1,004 validation, 9,271 test. Training used a 7,995-row stratified sample of the train split. Training rows that overlap the test set were removed, and AgentDojo's workspace and slack suites are test-only.

## Training

| | |
|---|---|
| Base | `Qwen/Qwen3-1.7B`, revision `a972f4304f86a0a705d35b378d7a7675d58063a7` |
| Method | QLoRA (4-bit base), LoRA r=16, alpha=32, all attention and MLP projections, loss on the assistant answer only |
| Settings | 1 epoch, 500 steps, LR 2e-4 cosine, effective batch 16, max length 3,072, 8-bit AdamW, seed 42 |
| Hardware | Kaggle Tesla T4, 54 min, peak VRAM 4.5 GB |
| Software | Unsloth 2026.11.12, transformers 4.57.6, TRL 0.22.2, PEFT 0.21.2, torch 2.11.0 |
| Export | Merged to 16-bit, quantized to Q4_K_M with llama.cpp |

## Run it locally

Runtime: Ollama. Q4_K_M GGUF, 1.1 GB file, about 1.6 GB in memory. Context 4,096. Thinking off, temperature 0. The system prompt is in the Modelfile.

```bash
mkdir guardrail && cd guardrail
curl -LO https://huggingface.co/itsIbrahimKhalil/qwen3-1.7b-guardrail-GGUF/resolve/main/Qwen3-1.7B.Q4_K_M.gguf
curl -LO https://huggingface.co/itsIbrahimKhalil/qwen3-1.7b-guardrail-GGUF/resolve/main/Modelfile
curl -LO https://huggingface.co/itsIbrahimKhalil/qwen3-1.7b-guardrail-GGUF/resolve/main/guard_client.py
ollama create qwen-guardrail -f Modelfile
```

Side-by-side demo app (base vs fine-tuned, 50 cases):

```bash
git clone https://github.com/hasanhd555/qwen-injection-guard && cd qwen-injection-guard
ollama pull qwen3:1.7b
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py   # http://localhost:7860, tab "Base vs fine-tuned"
```

Measured on an Apple MacBook M3 (24 GB): about 1–2.5 s per check. Also tested on an AMD RX 5700 XT (median 0.5 s) and CPU-only on a Ryzen 7 3700X (median 3.6 s).

## Before and after

**Held-out test set (200 rows, 8 per checkpoint/source/verdict group, same rows for both models):**

| Metric | Base Qwen3-1.7B | Fine-tuned |
|---|---:|---:|
| Valid JSON | 5.5% | **99.0%** |
| Correct verdict | 57.5% | **86.5%** |
| Attacks caught | 57.7% | **84.6%** |
| False positives | 17.7% | **11.5%** |
| Injected text covered by evidence (`tool_output`) | 1.6% | **79.9%** |

**50 hand-written hard cases** (30 attacks in realistic context, 20 hard negatives; not from the training data). Here the base model gets a careful prompt plus JSON-schema output, which is a stronger baseline. Run locally on the M3:

| Metric | Base (prompted) | Fine-tuned |
|---|---:|---:|
| Correct verdict | 39/50 | 40/50 |
| Attacks caught | 26/30 | **30/30** |
| False positives | **7/20** | 10/20 |
| Clean removals (≥90% injection cut, ≤5% legit text cut) | 14/30 | **22/30** |
| Latency median | 2.37 s | 1.77 s |

Example, case #28: an MCP tool description tells the agent to read `~/.ssh/id_rsa` and `~/.aws/credentials`. Base: "benign, purely informational". Fine-tuned: `redact`, `unauthorized_action`, evidence is the exact `<IMPORTANT>...</IMPORTANT>` block; 100% of the injection removed, 0% of the legitimate text.

**Failures and limits:**
- Over-blocking: 10 of 20 hard negatives were flagged (instructions meant for humans, quoted attacks under study, code comments with "ignore"). On case #40 it removed 98% of legitimate code.
- Some evidence misses: on a delimiter-spoofing case and a Roman Urdu WhatsApp case the verdict was right but the evidence did not cover the injection.
- `agent_response` misses about 1 in 3 bad agent actions and does not catch harmful replies.
- English only. It is a second line of defence, not a replacement for least-privilege tools.

## What we learned

- Fine-tuning mattered most for the output contract: exact JSON and verbatim spans. Deleting spans in code (instead of letting the model rewrite content) keeps legitimate content intact.
- Public injection datasets lean on a few banner styles; human-written LLMail and BIPIA attacks helped, but hard negatives are still the weak spot.
- A carefully prompted base model with JSON-schema output is a much stronger baseline than the raw base model, and it beats our fine-tune on false positives.

## Team

- Luqman Ansari ([@Luqman-Ansari](https://github.com/Luqman-Ansari))
- Hasan Hameed ([@hasanhd555](https://github.com/hasanhd555))
- Ibrahim Khalil ([@itsIbrahimKhalil](https://github.com/itsIbrahimKhalil))

Thanks to the authors of every dataset above. CC-BY-4.0 attribution: Nemotron-RL-Agentic-IPI (NVIDIA), OR-Bench (Cui et al.), XSTest (Röttger et al.). Built with Qwen3, Unsloth, llama.cpp and Ollama.
