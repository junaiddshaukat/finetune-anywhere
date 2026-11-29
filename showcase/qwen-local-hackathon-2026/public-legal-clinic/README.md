# Public Legal Clinic (Awami Qanooni Clinic)

A free, **offline** legal-information assistant for land and property problems in Punjab, Pakistan. It runs on a 2020 Intel laptop with no GPU, and it is meant as a "third place": somewhere to check what the patwari, the property dealer or even your own lawyer told you.

You describe your problem in **English, Urdu or Roman Urdu**. An offline search finds the most relevant sections of 10 land and property laws. A fine-tuned Qwen3-1.7B reads those sections and replies in your language with a **clinic card**:
- the issue
- where to go
- the law and section
- the time limit
- documents to gather
- next steps
- what to do if an official refuses or delays
- questions to ask your lawyer
- a plain explanation

The real law text is printed under every answer, so you can check it.

> General legal information, not legal advice. Always confirm with a lawyer or the relevant office.

## Results at a glance

**v2 with law search, on 30 unseen test questions** (10 English, 10 Urdu, 10 Roman Urdu):

| What we measured | Result |
| --- | --- |
| Writes the full clinic card | **100%** (30 of 30) |
| Answers in the user's language and script | **97%** (29 of 30) |
| Every Act it cites is a real Act | **93%** (25 of 27 answers) |
| Cites the correct section, **when the search found the right law** | **82%** (9 of 11) |
| Cites the correct section, overall | **33%** (9 of 27) |
| Says "this is outside our area" for off-topic questions | 0% (0 of 3) |

**How to read the two section rows:** the model uses the right law when it is given it. The overall figure is held back by the search, which finds the right section for only 41% of questions (11 of 27). It is a simple keyword search, so better retrieval should lift this number directly. The last row is the main weakness still to fix.

## How v2 compares

**v1** is our first fine-tune: 118 examples, with no law text in training. **v2** has 224 examples, and half of them include law text from the search (see [How v2 was trained](#how-v2-was-trained)). All figures are percentages of the same 30 test questions.

**With law search** (how the clinic is meant to be used):

| | Untrained Qwen3-1.7B | v1 | **v2** |
| --- | --- | --- | --- |
| Writes the clinic card | 0% | 13% | **100%** |
| Answers in the user's language | 43% | 80% | **97%** |
| Correct section in the card | 15% | 4% | **33%** |
| Cited Acts that are real | 71% | 75% | **93%** |
| Off-topic questions declined | 0% | 0% | 0% |

**Without law search** (the model on its own):

| | Untrained Qwen3-1.7B | v1 | **v2** |
| --- | --- | --- | --- |
| Writes the clinic card | 0% | 63% | **97%** |
| Answers in the user's language | 43% | 97% | **100%** |
| Correct section in the card | 0% | 0% | 0% |
| Cited Acts that are real | 0% | 35% | **81%** |
| Off-topic questions declined | 0% | 0% | 0% |

**What the comparison shows:**
- **v1 learned the format but broke when given law text.** Its card rate fell from 63% to 13%, because it had never seen law text in its input.
- **v2 was trained the way it is used, so it holds the format (100%) and uses the law.** Correct sections rose from 4% to 33%.
- **Without search, no model gets sections right.** A small model can't memorise section numbers from a few hundred examples. That is why the search matters.
- **The untrained model with search** writes the correct section somewhere in its prose about as often as v2 (37% against v2's 33%), because it copies numbers from the law text. But it never writes a clinic card, and it answers in the wrong language more than half the time.

**Notes on the figures:**
- "Cited Acts that are real" is a percentage of the answers that cited any law, so the base model's figures rest on very few answers (2 without search, 7 with search).
- The v1 with-search column ran as the 1.1 GB GGUF in Ollama on the Intel Mac. All other columns ran in Colab on the 4-bit models.
- Exact issue-category labels were 0% for every model; the models paraphrase the 11 fixed labels.

## Why it matters

- **Pakistan ranks 129th in the world for civil justice** (World Justice Project Rule of Law Index 2025).
- **1.44 million cases are pending** in Punjab's civil and sessions courts (Lahore High Court data, reported by Dunya News and Pakistan Observer).
- **Civil cases make up 64% of pending district-level cases** (Law and Justice Commission of Pakistan, reported in Dawn), and most of the civil backlog involves land disputes or land titling (Daily Times).

Land disputes (mutation, inheritance, qabza, tenancy, acquisition) fall hardest on people with the least access to legal help: older people, people with little schooling, women denied inheritance, and families abroad.

**Why fine-tune and not only prompt:**
- The job is a **fixed skill**: name the problem, the forum and the law, and always answer in the same structured card, in the user's own language and script, including Roman Urdu.
- The untrained model doesn't do this: 0% card format, and only 43% in the right language.
- A 1.7B model that does it runs fully offline on an old laptop. That suits a legal aid desk, a union council office or a court premises, with no internet and no data leaving the machine.

## How v2 was trained

**RAFT-style training.** v2 uses retrieval-augmented fine-tuning, in the spirit of RAFT (Retrieval-Augmented Fine-Tuning, UC Berkeley, 2024):
- In about half of the training examples, the top 3 law sections found by our offline search are placed above the question. The other half stay plain, so the model also works without search.
- The search is imperfect, so many examples include sections that don't fit the question. The model learns to use the right section and ignore the rest.
- The ideal answers are unchanged. They were written from the full statute text.

**Sources.** The full text of 10 statutes, downloaded from the official Punjab Code, PLRA and Pakistan Code portals (public government documents):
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

**Generation.** We gave the PDFs to **Qwen 3.7 Plus** in Qwen Chat and asked for clinic cards as JSON fields. We worked topic by topic in English, Urdu and Roman Urdu, and our code rendered every card into one fixed format.

**Automatic checks.** Every example was checked before use:
- every cited Act must be one of the 10 downloaded laws
- every cited section number must exist in that Act's text
- the answer must be in the same language and script as the question
- format, required fields and near-duplicates

**Results of the checks.** 224 of 240 generated examples passed (93%), split into 213 train and 11 validation. Of the 16 rejected, 11 answered in the wrong language, 5 cited a section not supported by the card, and 1 off-topic answer cited a law. **No example cited a non-existent section or Act.** About half of the training examples (104 of 213) include law text from the search.

**Coverage per category:**

| Category | Examples | Category | Examples |
| --- | --- | --- | --- |
| Out of scope | 39 | Partition | 17 |
| Buying checks | 27 | Acquisition | 17 |
| Heir left out | 20 | Registry and mutation | 15 |
| Illegal occupation (qabza) | 20 | Inheritance transfer | 11 |
| Tenancy | 20 | Wrong record | 10 |
| Sale agreement | 18 | Pre-emption | 10 |

The out-of-scope examples cover family, criminal, tax, labour, immigration, other provinces, complaints about one's own lawyer, and requests for fake documents.

**Test set.** 30 questions written in a **separate, fresh Qwen chat**: 10 English, 10 Urdu and 10 Roman Urdu, including 3 out of scope. Each answer key (expected category, forum, sections, deadline) is backed by word-for-word statute quotes, and **our code verified every quote against the downloaded texts.** A leakage check removes any training question too similar to a test question. Each test question is asked twice: plain, and with the search results above it.

**Training setup:**
- **Tool and platform:** Unsloth 2026.11.12 on a free Google Colab **Tesla T4**, following the hackathon's finetune-anywhere notebook.
- **Base model:** `Qwen/Qwen3-1.7B` (revision `a972f4304f86a0a705d35b378d7a7675d58063a7`), loaded in 4-bit, non-thinking mode.
- **Method:** QLoRA with rank 16, alpha 32 and dropout 0, on the q, k, v, o, gate, up and down projections.
- **Hyperparameters:** learning rate 2e-4, 3 epochs, batch size 2 with gradient accumulation 4 (effective 8), warmup 10%, adamw_8bit, seed 42, and max sequence length 4096 (law text makes Urdu prompts long).
- **Run:** 543 seconds of training, with 4.6 GiB peak GPU memory. Validation loss after each epoch was 1.05, then 0.78, then 0.74.
- **Export:** the adapter was merged and quantized to **Q4_K_M GGUF** (1.11 GB) with Unsloth's llama.cpp export.
- **Software versions:** torch 2.14.1+cu130, transformers 4.57.6, trl 0.22.2, peft 0.21.2, datasets 4.3.0.

## Example

> The government wants to build a new highway and has issued a notification that my agricultural land is needed for this public purpose. I received a notice to appear and state my objections, but I am not sure how much time I have to file them. Where should I submit my objection and what is the deadline?

The correct answer, from Land Acquisition Act 1894, Section 5A, is to object to the **Collector** within **thirty days** of the notification.

- **Untrained model, no search:** a long essay that sends the person to a "Land Records Office" with a deadline "within 15 days". Both are wrong.
- **v2 with search:** a clinic card naming the **Collector**, **thirty days**, and **Land Acquisition Act 1894, Sections 5 and 5A**. All three match the answer key, though it adds "Punjab" to the Act's name and its plain explanation is muddled.
- **For fairness:** given the same law text, the untrained model also finds the Collector, 30 days and Section 5A, but in an essay with no clinic card.

The full outputs are in `model.yaml`. There, "before" is the untrained model on its own and "after" is the full system (v2 plus search).

## Run it locally

Tested on a **2020 13-inch MacBook Pro (Intel Core i7, 32 GB RAM, no GPU)**.

1. Install [Ollama](https://ollama.com/download).
2. From https://huggingface.co/vagabond99/public-legal-clinic-qwen3-1.7b-v2, download the `.gguf` file and the `Modelfile` into one folder. Download `rag/clinic_rag.py` and `rag/sections.jsonl` into another folder.
3. In the model folder, run:

```bash
ollama create legal-clinic -f Modelfile
```

4. In the law-search folder, run:

```bash
python3 clinic_rag.py
```

**Notes:**
- The law search is plain Python with no installs. It is keyword search (BM25) over 557 statute sections, plus a small Urdu and Roman Urdu term list.
- The `Modelfile` must include the Qwen chat `TEMPLATE` (the one on the model page does). Without it, Ollama loops endlessly.
- Speed on the Intel Mac is about 25 tokens per second, so a full card takes about 15 seconds. (We measured this on v1, which has the same size and architecture; we haven't re-measured v2.)

## Limitations and next steps

**Limitations:**
- **Off-topic questions are not declined (0 of 3).** The model often invents an Act instead, such as a non-existent "Punjab Frauds Act 2025" for a forgery question.
- The model can still state wrong legal facts with confidence, and some Urdu answers repeat a line.
- Forum correctness wasn't auto-scored, and no lawyer has reviewed the answer keys yet.
- It must not be relied on for legal decisions.

**Next steps:**
1. **Semantic or hybrid search** (a small offline multilingual embedding model plus keywords), to lift the 41% retrieval ceiling.
2. **Fix off-topic behaviour**, with a small classifier or many more refusal examples that include law text.
3. Constrain the issue field to the 11 category labels.
4. A lawyer's review of the answer keys and a sample of answers.

**Scoring note:** "Writes the clinic card" checks that all required fields are present. An earlier version of our scorer also required an exact category label, which made it 0% for every model, so we split that into its own metric and re-scored the same saved outputs.

## Team

- Sherry (vagabond9-9)

**Credits:**
- Base model: Qwen3-1.7B (Apache-2.0).
- Training: [Unsloth](https://github.com/unslothai/unsloth), following the hackathon's [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) notebook.
- Data: generated with Qwen Chat (Qwen 3.7 Plus) from the statute texts.
- Statutes: Punjab Code, PLRA and Pakistan Code (public government documents).
