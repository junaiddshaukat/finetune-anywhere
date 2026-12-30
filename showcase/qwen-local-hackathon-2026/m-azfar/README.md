# Qwen3-1.7B Function Calling LoRA

A compact, zero-hallucination function calling adapter fine-tuned on `Qwen/Qwen3-1.7B` designed for **100% offline, local execution on everyday CPU hardware** with an ultra-lightweight memory footprint of under 2 GB RAM.

---

## What it does

This model empowers `Qwen3-1.7B` to act as an autonomous local function calling agent. When presented with user queries and JSON tool schemas, it reliably extracts structured arguments and outputs syntactically valid JSON tool calls (`{"name": "...", "arguments": {...}}`). 

Crucially:
- **Implicit Tool Calling:** It recognizes when a tool is needed from natural user language without requiring explicit prompt formatting instructions ("cheat sheets").
- **Zero Hallucination:** On general conversational or informational queries where no tools are applicable, it responds conversationally in plain text without fabricating fake function calls.

---

## Why we built it

While large language models (70B+) excel at tool calling, running them requires expensive cloud APIs or high-end multi-GPU workstations. In many real-world edge applications—such as robotics, desktop automation, privacy-critical enterprise workflows, and local assistants—agents must operate 100% locally with zero cloud dependencies and minimal RAM.

Out-of-the-box, compact base models like `Qwen3-1.7B` often default to conversational prose and explanations rather than executing tools when prompted implicitly. By applying a parameter-efficient LoRA adapter (`r=16, alpha=32`) with balanced domain mixing, we achieved a **100% tool triggering pass rate** and **98.9% generalization accuracy on 1,000 unseen APIs** while keeping the full local model footprint to just **1.11 GB (Base Q4_K_M)** + **34.8 MB (Adapter GGUF)**.

---

## Dataset

- **Source:** Supervised fine-tuning on [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2).
- **Domain Balancing:** To prevent positive-only mode collapse (where fine-tuned models hallucinate fake tools on plain conversation), we constructed a balanced training mix consisting of:
  1. Multi-domain function calls (finance, weather, navigation, utilities, calculators).
  2. Pure conversational dialog and negative test cases (requiring direct text responses with zero tool calls).
- **Out-of-Distribution Generalization Benchmark:** Held-out evaluation on **1,000 unseen enterprise tool schemas** from [`argilla/apigen-function-calling`](https://huggingface.co/datasets/argilla/apigen-function-calling).

---

## Training

- **Base Model:** `Qwen/Qwen3-1.7B`
- **Method:** Parameter-Efficient Fine-Tuning (LoRA)
- **Hyperparameters:**
  - Rank ($r$): 16
  - Scaling factor ($\alpha$): 32
  - LoRA Dropout: 0.05
  - Target Modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - Learning Rate: 2e-4 (Cosine scheduler)
  - Optimizer: AdamW (FP16 mixed precision)
  - Train/Evaluation Split: 90% train, 10% validation
- **Hardware & Environment:** Kaggle Notebook on single NVIDIA Tesla T4 GPU (~45 minutes training duration).
- **Artifacts Exported:** Hugging Face PEFT safetensors and standalone 16-bit GGUF adapter (`adapter_model_f16.gguf`).

---

## Run it locally

The model can be run 100% locally on CPU without CUDA or GPU hardware via `llama.cpp` or the interactive Streamlit Arena.

### Hardware Requirements
- **RAM:** Less than 2 GB total system memory.
- **Compute:** Everyday Intel/AMD CPU (6 cores recommended).
- **Disk:** ~1.2 GB storage.

### 1. Download Artifacts
- **Base Model (GGUF Q4_K_M):**
  Download `Qwen3-1.7B-Q4_K_M.gguf` from [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF).
- **LoRA Adapter (GGUF f16):**
  Download `adapter_model_f16.gguf` from [M-Azfar/qwen3-1.7b-function-calling-lora](https://huggingface.co/M-Azfar/qwen3-1.7b-function-calling-lora).

### 2. Run via llama-cli (Zero Setup)
```bash
llama-cli \
  -m Qwen3-1.7B-Q4_K_M.gguf \
  --lora adapter_model_f16.gguf \
  -p "<|im_start|>system\nYou are a helpful assistant with access to the following functions. Use them if required -\n[{\"name\": \"get_current_weather\", \"description\": \"Get weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"location\": {\"type\": \"string\"}}, \"required\": [\"location\"]}}]<|im_end|>\n<|im_start|>user\nWhat is the weather in Lahore right now?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" \
  -n 128 --temp 0
```

### 3. Run the Side-by-Side Streamlit Arena UI
To run an interactive head-to-head comparison app with real-time tool execution:
```bash
python -m streamlit run app.py
```

---

## Before and after

### Benchmark Comparison (Implicit Tool Calling & Negative Tests)

| Test Query | Base Model (Before Fine-Tuning) | Fine-Tuned Model (After Fine-Tuning) | Status |
| :--- | :--- | :--- | :---: |
| **Tool Query:** *"A jacket costs $120 and has a 25% discount. Can you compute the final discounted price?"* | Explains discount formula in natural language text. Emits 0 structured JSON. | `{"name": "calculate_discount", "arguments": {"original_price": 120, "discount_percentage": 25}}` | ✅ LoRA Correct |
| **Tool Query:** *"Calculate 2 to the power of 10."* | Answers `"The result of 2^10 is 1024."` in text. | `{"name": "calculator", "arguments": {"operation": "power", "a": 2, "b": 10}}` | ✅ LoRA Correct |
| **Tool Query:** *"What is the current weather in Lahore right now?"* | Asks user clarifying questions in text. | `{"name": "get_current_weather", "arguments": {"location": "Lahore, Pakistan"}}` | ✅ LoRA Correct |
| **Negative Chat:** *"What is the capital of France?"* | `"The capital of France is Paris."` | `"The capital of France is Paris."` | ✅ Both Clean (Zero Hallucination) |
| **Negative Chat:** *"Explain how photosynthesis works in two sentences."* | Explains photosynthesis in prose. | Explains photosynthesis in prose with 0 tool hallucination. | ✅ Both Clean (Zero Hallucination) |

### Out-of-Distribution Benchmark on 1,000 Unseen APIs (`argilla/apigen-function-calling`)

| Metric | Base Model (`Qwen3-1.7B`) | Fine-Tuned Model (`+LoRA`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Valid JSON Rate** | 98.0% | **99.9%** | **+1.9 pp** |
| **Tool Name Accuracy** | 97.0% | **98.9%** | **+1.9 pp** |
| **Exact Argument Accuracy** | 75.9% | **76.8%** | **+0.9 pp** |


