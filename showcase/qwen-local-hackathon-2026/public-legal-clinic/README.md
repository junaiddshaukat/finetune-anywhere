# Public Legal Clinic (Awami Qanooni Clinic)

## What it does

A free, offline "third place" for people in Punjab, Pakistan who face land and property problems. Next to their lawyer, relatives and the officials they deal with, it gives them a second reference point to compare advice against.

A person describes their situation in **English, Urdu or Roman Urdu**. The fine-tuned Qwen3-1.7B model replies with a fixed **clinic card** in the same language:

- **Issue:** one of 11 categories (buying checks, sale agreement, registry/mutation, wrong record, inheritance transfer, heir left out, illegal occupation, partition, tenancy, acquisition, pre-emption) or out of scope
- **Where to go:** the office, officer, court or tribunal
- **Law:** the Act and section it relies on
- **Time limit**
- **Documents to gather** and **next steps**
- **If you are refused or delayed:** the appeal or higher authority the law provides
- **Questions to ask your lawyer**
- **A plain explanation**

It gives general legal information, not legal advice, and it declines questions outside Punjab land and property law.

## Why we built it

Land and property disputes in Punjab (mutation, inheritance, qabza, tenancy, acquisition) affect people with the least access to legal help: older people, people with little schooling, women denied inheritance, families abroad. Many rely on the word of a patwari, a property dealer or a relative, or pay a lawyer without understanding the process.

We fine-tuned rather than only prompting because the job is a **fixed skill**: classify the problem, name the forum and the law, and always answer in the same structured card in the user's own language and script, including Roman Urdu. A small base model does not do this reliably out of the box (see the results below), and a 1.7B model that does it runs fully offline on an old laptop. That makes it suitable for a legal aid desk, a union council office or a court premises, with no internet and no data leaving the machine.

## Dataset

**Sources.** The full text of 10 statutes, downloaded on 24 November 2026 from the official Punjab Code, PLRA and Pakistan Code portals (public government documents):
- Punjab Land Revenue Act 1967
- Punjab Land Records Authority Act 2017
- Registration Act 1908
- Transfer of Property Act 1882
- West Pakistan Muslim Personal Law (Shariat) Application Act 1962
- Specific Relief Act 1877
- Punjab Protection of Ownership of Immovable Property Act 2025 (version including the 2026 amendment)
- Punjab Rented Premises Act 2009
- Land Acquisition Act 1894
- Punjab Pre-emption Act 1991

**Generation.** We gave the PDFs to **Qwen 3.7 Plus** in Qwen Chat and asked it for clinic cards as JSON fields (question, issue category, where to go, law and section, time limit, documents, next steps, if refused, questions for a lawyer, explanation). We worked topic by topic in English, Urdu and Roman Urdu, and our code then rendered every card into one fixed format. 130 examples were generated, covering:
- buying checks and overseas buyers
- sale agreements
- registry and mutation delays
- wrong or fake records
- inheritance transfer and heirs left out
- partition
- illegal occupation (qabza), including families living abroad
- out of scope

**Automatic checks (our pipeline).** Every example was checked before use:
- every cited Act must be one of the 10 downloaded laws
- every cited section number must exist in that Act's text
- the answer must be in the same language and script as the question
- format and required fields
- near-duplicate questions

**118 of 130 passed (91%).** Of the 12 rejected, 11 were Roman Urdu questions answered in English and 2 cited a section not listed in the card (some examples failed more than one check). **Zero examples cited a non-existent section or Act.** We also spot-checked that the cited sections fit the situations: for example, sale disputes cite the Specific Relief Act's specific-performance and rescission sections, and record disputes cite the Land Revenue Act's sections on record disputes and declaratory suits.

**Split.** 113 train, 5 validation and 30 held-out test examples. The test set was written in a **separate, fresh Qwen chat** (10 English, 10 Urdu, 10 Roman Urdu; 3 out of scope). Each answer key (expected category, forum, sections, deadline) comes with word-for-word quotes from the statutes, and **our code verified all 30 quotes against the downloaded texts.** The verification ignores punctuation and footnote markers, and allows "..." elisions with each fragment matched in order. A leakage check confirmed that no test question is a near-duplicate of a training question.

**Known gap.** Because of time, the training data covers 9 of the 11 issue categories plus out of scope. It has **no tenancy, acquisition or pre-emption examples**, although the test set includes them.

## Training

- **Tool and platform:** Unsloth 2026.11.12 on a free Google Colab **Tesla T4**, following the hackathon's finetune-anywhere Colab notebook.
- **Base model:** `Qwen/Qwen3-1.7B` (revision `a972f4304f86a0a705d35b378d7a7675d58063a7`), loaded in 4-bit, with non-thinking mode set in the chat template.
- **Method:** QLoRA with rank 16, alpha 32 and dropout 0, on the q, k, v, o, gate, up and down projections.
- **Hyperparameters:** learning rate 2e-4, 3 epochs, batch size 2 with gradient accumulation 4 (effective 8), warmup 10%, adamw_8bit optimizer, max sequence length 2048, seed 42. The loss covers the full rendered conversation.
- **Software versions:** torch 2.14.1+cu130, transformers 4.57.6, trl 0.22.2, peft 0.21.2, datasets 4.3.0.
- **Training time:** 240 seconds. **Peak GPU memory:** 4.5 GiB.
- **Loss:** training loss fell from 3.11 to 0.76. Validation loss after each epoch was 1.40, then 0.88, then 0.80.
- **Export:** the adapter was merged and quantized to **Q4_K_M GGUF** with Unsloth's llama.cpp export.

## Run it locally

Tested on a **2020 13-inch MacBook Pro (Intel Core i7, 32 GB RAM, no GPU)**.

1. Install [Ollama](https://ollama.com/download).
2. Download `public-legal-clinic-q4_k_m.gguf` and `Modelfile` from https://huggingface.co/vagabond99/public-legal-clinic-qwen3-1.7b into one folder.
3. In Terminal, in that folder:

```bash
ollama create legal-clinic -f Modelfile
ollama run legal-clinic
```

- **Runtime:** Ollama, Q4_K_M GGUF (1.11 GB), context 4096, temperature 0.2, repeat penalty 1.15, max 900 tokens.
- **Important:** the `Modelfile` must include the Qwen chat `TEMPLATE` with an empty think block (non-thinking mode), as in the corrected Modelfile on the Hugging Face page. Our first Modelfile had no template, and the model looped endlessly and produced broken text on the Mac.
- **System prompt:** included in the `Modelfile`. It is the same prompt used in training.
- **Speed on the Intel Mac:** about 25 tokens per second (24.9 measured with `ollama run --verbose`), so a full clinic card of about 320 tokens takes around 15 seconds, CPU only, no GPU

## Before and after

Same 30 held-out questions, same 4-bit base model, greedy decoding, scored automatically by `score.py`. These numbers are from before the GGUF export.

| Metric | Base Qwen3-1.7B | Fine-tuned | Fine-tuned + law search (RAG) |
| --- | --- | --- | --- |
| **Names a correct section anywhere in the answer** | 0/27 (0%) | 0/27 (0%) | **10/27 (37%)** |
| **Uses the clinic card structure** | 0/30 (0%) | **19/30 (63%)** | 4/30 (13%) |
| **Answers in the user's language and script** | 13/30 (43%) | **29/30 (97%)** | 24/30 (80%) |
| Cites an expected section in the card's law field | 0/27 (0%) | 0/27 (0%) | 1/27 (4%) |
| Picks the exact issue category label | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) |
| Recognises out-of-scope questions | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |

**About the RAG column.** The first two columns ran in Colab (4-bit model, greedy decoding). The RAG column ran the 1.1 GB Q4_K_M GGUF in Ollama on the Intel Mac, at temperature 0.2. Each question was given the top 3 statute sections found by the offline BM25 search. The law search put a correct section in front of the model for 11 of 27 questions, and the model then named a correct section in 10 of them, up from zero. The cost: the extra text often pushed the model off the card format and, in Urdu script, sometimes off the user's language. Because the runtime also changed, part of that drop may come from the GGUF/Ollama setup rather than from retrieval. Running the same GGUF without retrieval is the next check. The "anywhere in the answer" row is a looser check, added after the run and applied the same way to all three columns.

**A note on how we scored.** In our first scoring run, the card-structure metric also required the issue label to match one of our 11 fixed category names exactly. That made it 0% for both models, even though the fine-tuned model clearly writes the card. We split this into two metrics (card structure, and exact category) and re-scored the **same saved outputs**. Nothing was re-generated.

**Example: the first held-out question** (the full base and fine-tuned outputs are in `model.yaml`):

> The government wants to build a new highway and has issued a notification that my agricultural land is needed for this public purpose. I received a notice to appear and state my objections, but I am not sure how much time I have to file them. Where should I submit my objection and what is the deadline?

According to the answer key, backed by a verified quote from the Land Acquisition Act 1894, Section 5A, the person can object within **thirty days** of the notification, and the objection goes to the **Collector**.

- **The base model** writes a long essay. It sends the person to a "Land Records Office", says the deadline is "within 15 days" (wrong), and invents an office name.
- **The fine-tuned model** answers in the clinic card format, and its next step says to submit the objection in writing to the Collector. But it also cites a non-existent "Land Revenue Act 1962", puts Civil Court as where to go, and says the law states no time limit.

**What this shows.** Fine-tuning reliably taught the **skills**: the card format, and answering in the user's own language, including Roman Urdu and Urdu script. It did **not** teach the **facts**: the exact category labels, the right section numbers and the deadlines. That's not surprising with 113 examples and 4 minutes of training on a 1.7B model with no retrieval. Out-of-scope refusal wasn't learned either, from only 10 examples. The base model also scored 0% on exact category and section, so neither model gets the legal facts right without retrieval. Adding offline law search (third column) took correct section citations from 0% to 37%, but cost card format and language consistency, so the next version needs to train the model on examples that include retrieved law text.

**Limitations.** This model can give wrong legal facts with confidence: wrong Acts, wrong sections, wrong deadlines. It must not be relied on for legal decisions. Forum correctness was not auto-scored, because the answer key and the answer may be in different scripts.

## Bonus: offline retrieval prototype (built on the night)

A 150-line Python script (standard library only) searches the 557 sections we split out of the 10 Acts with BM25. Roman Urdu and Urdu words like *intiqal*, *qabza* and *shufa* are mapped to the English statute terms. The script passes the top 3 sections to the fine-tuned model in Ollama, and prints the real law text under the answer so the user can check it.

First test, *"Mere plot par qabza ho gaya hai, main kya karun?"*:
- **Without retrieval,** the model cited Acts that do not exist.
- **With retrieval,** it sent the user to the Civil Court under the **Specific Relief Act 1877, Section 9**, the correct remedy for being dispossessed.

It still said there was no time limit (Section 9 has six months), and one of the three retrieved sections was off-topic. This is a single manual test, not a scored result. Scoring it on the 30 held-out questions is the next step.

## What we learned

- **What helped:**
  - The fixed card format, rendered by code. The model picked it up quickly, and it made scoring objective.
  - Checking every generated example against the statute text. Zero invented sections or Acts got into the training data.
  - Telling the generator explicitly to write every field in the question's language.
- **What failed:**
  - Closed-book fine-tuning didn't teach the legal facts at this data size. The model learned to produce sections that *look* right (an Act name and a section number) without getting them right.
  - We ran out of time to generate data for tenancy, acquisition and pre-emption.
- **What we'd do next:**
  1. Add retrieval over the statute sections we've already parsed, so the law and time-limit fields are filled from the real text.
  2. Generate the missing topics and many more out-of-scope examples.
  3. Train for longer, or on Qwen3-4B, and constrain the issue field to the 11 fixed category labels.
  4. Have a lawyer review a sample of the answer keys.
- **What remains uncertain:** how much quality is lost after Q4_K_M quantization. The scores above are from the 4-bit training model, before the GGUF export.

## Team

- Sherry (vagabond9-9)

**Credits:**
- Base model: Qwen3-1.7B (Apache-2.0).
- Training: [Unsloth](https://github.com/unslothai/unsloth), following the hackathon's [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) Colab notebook.
- Training and test data: generated with Qwen Chat from the statute texts.
- Statutes: Punjab Code, PLRA and Pakistan Code (public government documents).
