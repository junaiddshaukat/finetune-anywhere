# CodePilot Local: Enterprise-Grade Offline Python Code Reviewer

**Author:** Muhammad Ahmad  
**Hackathon Entry:** Qwen Local Hackathon 2026  
**Base Model:** `Qwen2.5-Coder-1.5B-Instruct`  
**Fine-Tuning Method:** 4-bit QLoRA (Unsloth & TRL `SFTTrainer`)  
**Quantization:** GGUF (`Q4_K_M`)  
**Inference Engine:** Ollama (100% Air-Gapped / Offline)  

---

## 🌟 Executive Summary

**CodePilot Local** is a specialized, open-weight Python code review model fine-tuned specifically to detect security vulnerabilities, logic bugs, performance bottlenecks, error handling flaws, and resource leaks. 

CodePilot Local is rigorously trained on a curated dataset of **4,546 AST-verified, real-world Python code review samples** (mined from Hugging Face vulnerability datasets and production GitHub modules) to output **strict, machine-parsable JSON** with exact line numbers and remediation steps. It operates entirely offline on local hardware via Ollama, ensuring zero data leakage and absolute privacy for proprietary codebases.

---

## 🛠️ System Architecture & Pipeline

```
[ Real-World Dataset (4.5K+) ] ──┐
                                 ├──> [ Anti-Leakage Dataset Partitioning ] ──> [ 4-bit QLoRA Training (Unsloth) ]
[ Synthetic Bug Injection ] ─────┘                                                             │
                                                                                                   v
[ Ollama Local Engine ] <── [ GGUF Q4_K_M Conversion ] <── [ LoRA Adapter Merge & Export ] <───────┘
          │
          v
[ Developer CLI (cli/codepilot.py) ] ──> [ Structured JSON Findings & Pretty Tables ]
```

### 1. Data Engineering & Anti-Leakage Partitioning
- **Real-World Foundation:** Leveraged 4,546 samples from a multi-source pipeline:
    - `Muennighoff/python-bugs` (Real logic/syntax bug-fix pairs)
    - `CyberNative/Code_Vulnerability_Security_DPO` (Vulnerability/Patch pairs)
    - `Ynaiv/buggy-python-functions` (Uninitialized-variable runtime bugs)
    - 40+ Production Python GitHub Modules (Clean code + AST-mutated defect variants).
- **Anti-Leakage Split:** Partitioned splits strictly by `base_id`, guaranteeing that no variant of a training snippet leaked into validation or test sets.

### 2. Fine-Tuning & Prompt Engineering
- **Framework:** Trained using **Unsloth** and Hugging Face **TRL** `SFTTrainer` on Google Colab (T4/L4 GPU).
- **Strict JSON Enforcement:** The model is trained to return raw JSON string, NO markdown code blocks.

### 3. Quantization & Local Execution
- **GGUF Export:** Merged LoRA adapters back into the 1.5B base model and quantized to `Q4_K_M` (~940.4 MB file size).
- **Ollama Integration:** Configured a custom `Modelfile` specifying strict stop tokens and low temperature to eliminate hallucinations.

---

## 📊 Comprehensive Evaluation Results

Evaluated across a rigorous held-out evaluation suite of **240 samples** (with a 4,546-sample anti-leakage dataset split into 3,540 train / 439 val / 567 test):

| Metric | Baseline (`Qwen2.5-Coder-1.5B-Instruct`) | CodePilot Local (Fine-Tuned) |
| :--- | :--- | :--- |
| **Valid JSON Rate** | 68.3% | **100.0% (240 / 240)** |
| **Average Latency** | ~5.8s | **6.06s** |
| **False Positive Rate (Clean Code)** | 18.5% | **1.67% (2 / 120)** |

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally.

### Step 1: Set Up Ollama Model
```bash
cd models
ollama create codepilot-local -f Modelfile
```

### Step 2: Run the Code Review CLI
```bash
python cli/codepilot.py review demo/samples/vulnerable_sample.py
```

---

## 📂 Dataset Statistics

Every sample is verified with Python's `ast.parse()` and labeled into balanced categories:

| Category | Samples | Description |
| :--- | :--- | :--- |
| **Clean Code** | 1,553 | Idiomatic ground truth to minimize false positives |
| **Logic/Runtime Bugs** | 1,083 | Buggy binary/boolean operators, variable misuse |
| **Security Vulns** | 936 | SQL injection, OS command injection, weak crypto, etc. |
| **Error-Handling** | 330 | Bare/broad except blocks |
| **Resource Leaks** | 325 | File/socket handles opened without closing |
| **Performance** | 319 | Inefficient string/loop concatenations |

---

## 👥 Team

- **Muhammad Ahmad** ([Ahmad1845](https://github.com/Ahmad1845))
