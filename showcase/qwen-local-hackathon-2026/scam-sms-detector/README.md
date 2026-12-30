# Scam SMS Detector for Pakistan

## What it does

Paste one SMS (Roman Urdu, English or mixed). A fine-tuned Qwen3-0.6B running offline on a laptop CPU replies
with one JSON object: `label` (scam, suspicious or safe), a short `type` and a one-sentence `reason`. A local
Gradio page shows it in red, yellow or green.

## Why we built it

Pakistani families, especially older relatives, receive fake BISP, wallet-block, courier and prize messages.
SMS are private, so the check should run on the device. The base model with our system prompt flagged 82.5% of
safe messages in our test, so a prompt alone was not enough.

## Dataset

- **Training:** 725 synthetic messages kept from 729 generated (4 dropped for mentioning a held-out family).
  Split: 653 train (324 scam, 109 suspicious, 220 safe) and 72 validation (36 / 12 / 24).
- **Teachers:** scam rows from `Qwen/Qwen3.8-27B` (ModelScope API); suspicious and safe rows from
  Qwen3.7-Plus (chat.qwen.ai), both on 28 November 2026.
- **Test:** 100 messages, **AI-assisted synthetic** (drafted with Claude, not hand-written), **human review
  pending**. Groups: 30 seen scams, 15 unseen scams, 15 suspicious, 25 safe everyday, 15 safe hard.
- **Held out of training:** PTA SIM block, FBR tax refund and crypto/investment scams.
- **Masking:** mobile numbers become `[PHONE]`, links `[LINK]`, one-time codes `[OTP]`.
- **Licence:** CC BY 4.0. **Data:** https://huggingface.co/datasets/freakingjerry/scam-sms-pk

## Training

Unsloth on a free Colab T4, using the
[finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) notebook (commit `f0cfd05`).
Base `Qwen/Qwen3-0.6B` (loaded revision `e86f5289a2ca40ab7114071959dc2079cf97cb3c`, 4-bit). LoRA rank 16,
alpha 32; 2 epochs; learning rate 2e-4; batch 8 with 2 accumulation steps; max length 512; seed 42; thinking off.
Training took 168 seconds. Validation loss: 0.720 after epoch 1, 0.657 after epoch 2.
unsloth 2026.11.12, torch 2.14.1, transformers 4.57.6, trl 0.22.2, peft 0.21.2.

## Run it locally

Download `Qwen3-0.6B.Q4_K_M.gguf` from https://huggingface.co/freakingjerry/scam-sms-detector-qwen3-0.6b-gguf into
a clone of https://github.com/asharr-1shera23z/scam-sms-detector, then:

```bash
ollama create scam-sms -f Modelfile
pip install -r requirements.txt
python src/app.py            # http://127.0.0.1:7860
python src/eval_ollama.py scam-sms
```

Quantization Q4_K_M (397 MB file, 539 MB loaded in Ollama 0.40.19), context 1024, temperature 0.
Tested on Intel Core i5-1135G7, 16 GB RAM, CPU only: median 2.71 s per SMS, 63.2 tokens/s.
The system prompt is in `prompts/system.txt`. Keep the template in our `Modelfile`: Ollama did not import the
chat template from the GGUF.

## Before and after

Same 100 test messages. Accuracy is the exact 3-class label; scams caught counts scam or suspicious.

| System | Accuracy | Scams caught | False alarms | Invalid output | Unseen scams caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword baseline (TF-IDF) | 87.0% | 84.4% | 2.5% | 0% | 80.0% |
| Qwen3-0.6B base | 50.0% | 100% | 82.5% | 2.0% | see note |
| + LoRA (Colab, before export) | 84.0% | 91.1% | 10.0% | 0% | 80.0% |
| + LoRA, Q4_K_M on laptop | 70.0% | 77.8% | 12.5% | 0% | 80.0% |

Note: the base model's high catch rate comes from calling almost everything a scam.

Held-out example, `Your OTP for HBL login is [OTP]. Do not share it with anyone, including bank staff.`

- **Base:** `"label": "scam"`
- **Fine-tuned:** `{"label": "safe", "type": "bank OTP", "reason": "A bank OTP is a code that only you can use to log in."}`

### What it still gets wrong

- **The keyword baseline beats our model on overall accuracy** and on false alarms.
- **Quantization hurt a lot:** 84% before export, 70% at Q4_K_M. The Q4 model never answers `suspicious` (0 of 15).
- **Misses obvious unseen scams:** `PTA notice: aapki SIM band ho jayegi ... [PHONE] pe call karein` is labelled safe.
- **Real bank warnings** that mention an official helpline are sometimes flagged as scams (safe hard: 80% accuracy).
- **Reasons can be wrong** even when the label is right, or read oddly.

Do not rely on it to decide that a message is safe.

## What we learned

- Check the template after import: Ollama fell back to a bare prompt for our GGUF.
- Always re-score the exported file; notebook numbers did not carry over to Q4_K_M.
- Limits: small synthetic test set without human review; scam and non-scam training rows came from different
  teacher models; about 92% of generated suspicious rows contain a phone number; masked links mean the model
  cannot tell an official domain from a fake one.

## Team

Muhammad Ashar Sheraz ([asharr-1shera23z](https://github.com/asharr-1shera23z)).
Thanks to Qwen, Unsloth, Ollama and the finetune-anywhere starter. Claude helped write code and the test set.
