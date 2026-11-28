# Qwen3-1.7B Tool-Calling LoRA Study

Full notebooks, charts and results: https://github.com/aysh34/qwen3-1.7b-tool-calling-lora-study

Model (Q4_K_M GGUF): https://huggingface.co/AyshSaleem/qwen3-1.7b-toolcall-lora-gguf

Demo video: https://x.com/ayeshasaleem85/status/2126689464986784107

## What it does

A small Qwen3-1.7B model that reads a user request plus a list of available tools and returns structured tool calls (tool name and JSON arguments), including several calls when the request needs more than one. It is for developers who want a model small enough to run on a laptop that still calls tools reliably.

## Why we built it

Small models often fail at structured output. On the Berkeley Function Calling Leaderboard, Qwen3-1.7B sits at rank 71 with 28.41% overall accuracy. That is a different benchmark from ours and not directly comparable, but it motivated the question: can a short LoRA run fix tool-call reliability on a 1.7B model? Fine-tuning was needed because the base model failed to produce any parseable tool call on 442 of 800 held-out prompts, usually by writing a long `<think>` block and running out of its token budget before emitting the call.

## Dataset

- Source: [Salesforce xLAM function-calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (gated; accept its conditions to download).
- Review: we parsed every record and checked tool names, required arguments and argument types. We removed 27 functions whose gold answers omitted required arguments and rows with more than 5 answers. 54,819 of 60,000 records were kept.
- Split (seed 42): 80/10/10 into train, validation and evaluation; training capped at 8,000 rows, of which the first 4,000 were used. Validation used a random 500 rows. Evaluation used a random 800 rows from the held-out evaluation split, never seen in training.
- The JSONL files are not published because GitHub push protection flagged token-like text inside some dataset prompts. The data preparation notebook recreates them.

## Training

- Tool: Unsloth 2026.11.12 with TRL 0.22.2, Transformers 4.57.6, PyTorch 2.11.0. Method: LoRA on the 4-bit base `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (Qwen/Qwen3-1.7B).
- LoRA: rank 16, alpha 32, dropout 0, on q/k/v/o/gate/up/down projections. 17,432,576 trainable parameters (1.00%).
- Optimization: learning rate 2e-4 with linear schedule and 5% warmup, 3 epochs, AdamW 8-bit, weight decay 0.01, max sequence length 4,096, seed 42. Configured as batch size 2 with gradient accumulation 4; Unsloth packing was on by default, giving 541 packed rows per epoch and 1,623 steps. Final training loss 0.335.
- Hardware and time: Kaggle Tesla T4, 82.6 minutes. Data preparation and the baseline evaluation were run on a Colab Tesla T4.
- Export: the adapter was merged and exported to a Q4_K_M GGUF (1.11 GB) with the part 3 notebook.

## Run it locally

Tested in LM Studio on a Lenovo Yoga 7i (Intel Core i7-1355U, 16 GB RAM, integrated graphics, no discrete GPU).

1. In LM Studio open the Discover tab and search `AyshSaleem/qwen3-1.7b-toolcall-lora-gguf` (or paste the Hugging Face URL above), then download `Qwen3-1.7B.Q4_K_M.gguf` (1.11 GB).
2. Load the model and set the context length to 4096, the length used in training.
3. Use this system prompt, the same one used in training:

```
You are a precise tool-calling assistant. Given a user query and a list of available tools, output ONE OR MORE tool calls. Each tool call must use the name and arguments of an available tool. If multiple tools are required, emit multiple tool calls.
```

4. Provide your tool definitions in the request and ask your question. The model replies with `<tool_call>{...}</tool_call>` blocks.

## Before and after

Evaluation on the same 800 held-out prompts, greedy decoding, 256 new tokens maximum:

| Metric | Base model | Fine-tuned | Change |
| --- | --- | --- | --- |
| Parse rate | 44.75% | 99.88% | +55.13 points |
| Tool-name accuracy | 40.62% | 97.12% | +56.50 points |
| Full call accuracy | 35.50% | 78.62% | +43.12 points |

How we judged: parse rate counts prompts where at least one tool call could be extracted; tool-name accuracy compares the multiset of predicted and expected tool names; full call accuracy requires every call's name and arguments to match exactly (numbers compared after rounding to 6 decimals).

Of the 800 base-model prompts, 442 produced no parseable call, 33 had the wrong tool names and 41 had right names but wrong arguments.

Example from the held-out set, same prompt and settings for both models:

Prompt: `Flatten this complex nested list: [[1, [2, 3]], [4, [5, 6]], 7, [8, [9, 10]]].`

Base model:

```
<tool_call>
{"name": "flatten_list", "arguments": {"nested_list": [[1, [2, 3]], [4, [5, 6]], 7, [8, [9, 10]]]}
</tool_call>
```

Fine-tuned model:

```
<tool_call>
{"name": "flatten_list", "arguments": {"nested_list": [[1, [2, 3]], [4, [5, 6]], 7, [8, [9, 10]]]}}
</tool_call>
```

Both pick the right tool and arguments, but the base output is missing its final closing brace, so it is not valid JSON and counts as a parse failure. The fine-tuned output closes the JSON correctly.

## What we learned

A 4,000-example LoRA run was enough to make a 1.7B model almost always emit a parseable tool call (44.75% to 99.88%) and pick the right tool (97.12%); most remaining errors are in arguments. Checking the dataset first mattered: 27 functions had gold answers missing required arguments, and filtering them out kept the model from learning to omit them. Still uncertain: how well this generalizes beyond xLAM, how the GGUF compares to the 4-bit LoRA model on the same benchmark, and multi-turn tool use.

## Team

- Ayesha Saleem ([@aysh34](https://github.com/aysh34))

Credits: Qwen team (Qwen3-1.7B), Salesforce (xLAM / APIGen dataset), Unsloth, the Berkeley Function Calling Leaderboard for benchmark context, and Qwen Pakistan for the hackathon.
