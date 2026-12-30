# Roman-Urdu and English Tool-Caller

## What it does

You type or say a command in Roman-Urdu, English or a mix. The model replies with JSON only. The JSON lists the tool calls to run. A command can produce several calls, or a refusal when the request is unsupported or the time is unclear.

Tools: `set_alarm`, `add_reminder`, `add_note`, `send_message`, `toggle_device`, `none`.

Example: `bhai pankha to chala do` becomes `{"calls":[{"tool":"toggle_device","args":{"device":"fan","state":"on"}}]}`.

## Why we built it

Many people in Pakistan write Urdu in Latin letters, mixed with English. General models answer these commands in their own made-up formats. A small model that always returns one fixed JSON shape can run on a laptop CPU with no internet. It could later run on a phone or a home hub. I only tested a desktop CPU.

## Dataset

- Training data: 600 examples, plus 40 validation examples. I wrote the command templates, the contact names and the note, reminder and message texts by hand. A script fills the templates and computes every label, so the labels follow fixed rules.
- The vocabulary tables for Roman-Urdu clock phrases (sawa, saarhe, paune, dedh), day words (kal, parso) and device names, plus the generator and scoring scripts, came from a kit written with AI assistance (Claude). I did not use AI to write training examples or evaluation commands.
- Dates are relative tokens such as `tomorrow` and `next_fri`, not calendar dates.
- Evaluation: 40 commands I wrote by hand, including 6 multi-call commands and 8 refusals. A script checks that none of them appear in the training or validation data.
- No private data and no scraped data.

## Training

- Base: Qwen/Qwen3-1.7B, revision FILL-IN (from `run.json`, `loaded_base_revision`), quantized to 4-bit at load.
- Method: QLoRA with Unsloth and TRL. Rank 16, alpha 32, learning rate 2e-4, 3 epochs, batch size 1 with 4 gradient accumulation steps, maximum length 1024, seed 42, Qwen3 non-thinking chat template.
- Hardware: free Colab T4. Training time: FILL-IN seconds (from `run.json`, `training_seconds`).
- Software versions: FILL-IN (from `run.json`, `package_versions`).
- I trained three runs. Run 1 used 300 examples. Run 2 used 600 examples with more weight on unclear times and fractions. Run 3 used the Run 2 data and trained on answer tokens only. The submitted model is Run 2.

## Run it locally

```bash
pip install -U huggingface_hub
hf download bilalnadeem614/roman-urdu-tool-caller-gguf Qwen3-1.7B.Q4_K_M.gguf --local-dir .
```

Save this as `Modelfile` next to the file. The template matches how the model was trained.

```
FROM ./Qwen3-1.7B.Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 2048
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""
SYSTEM """Convert the user's command into tool calls. Tools: set_alarm, add_reminder, add_note, send_message, toggle_device, none. Reply with JSON only."""
```

```bash
ollama create tool-caller -f Modelfile
ollama run tool-caller "bhai pankha to chala do"
```

Runtime: Ollama. Quantization: Q4_K_M. Context: 2048. Tested on CPU only, no GPU.

## Before and after

Same held-out prompt, same generation settings, before GGUF export:

| | Output |
| --- | --- |
| Prompt | `bhai pankha to chala do` |
| Base Qwen3-1.7B | a code fence containing an empty object, `{}` |
| Fine-tuned | `{"calls":[{"tool":"toggle_device","args":{"device":"fan","state":"on"}}]}` |

Scoring uses a strict script. The output must be bare JSON in the exact shape, with every argument correct. It does not strip code fences or repair output.

| Model | Exact match (40 held-out commands) | Valid JSON in the required shape | Valid schema |
| --- | --- | --- | --- |
| Base Qwen3-1.7B | 0/40 | 0/40 | 0/40 |
| Run 1 (300 examples) | 27/40 | 40/40 | 40/40 |
| Run 2 (submitted) | 25/40 | 40/40 | 39/40 |
| Run 3 | 21/40 | 40/40 | 39/40 |
| Run 2 as Q4_K_M GGUF in Ollama | 23/40 | 39/40 | 37/40 |

Valid schema means known tool names and allowed argument values. For example, `tonight` is not an allowed day, so that output fails the schema.

Run 2 as GGUF: 100% on notes, messages and device toggles. The mean time was 2.2 seconds per command on a CPU.

Limitations:
- Alarms are weak: 1 of 7 exact. The model often gets small times wrong, such as paune 8 (it says 08:00, not 07:45) or invented minutes.
- It often writes `today` when the command says `kal`.
- It rarely refuses unclear times such as `kal 9 baje alarm rakhna`.
- Scores moved by up to 6 commands between runs, so differences of a few commands are noise on a 40-command test.
- One GGUF output was broken JSON and one invented a tool name (`set_reminder`).

## What we learned

- Fine-tuning moved the model from 0 outputs in the required shape to almost always valid JSON in that shape.
- Adding more data from the same templates did not help. Training only on answer tokens did not help either.
- Exact time arithmetic is hard for a 1.7B model. A better design would let the model extract the spoken time and let code convert it.
- The Ollama chat template must match training. Without it, the model repeated the input.

## Team

Muhammad Bilal Nadeem, [@bilalnadeem614](https://github.com/bilalnadeem614). Base model: Qwen3 by the Qwen team (Apache-2.0). Tools: Unsloth, TRL, Ollama, Google Colab.
