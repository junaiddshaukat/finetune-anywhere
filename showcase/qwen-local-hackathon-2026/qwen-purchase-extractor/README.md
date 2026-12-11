# Qwen3 Purchase Request Extractor

My first fine-tuning experiment, built using the finetune-anywhere starter recipe for the Qwen Local Hackathon. The model extracts an item, quantity and priority from a purchase request and returns them as JSON.

## Data and training

I used the provided [JSON extractor dataset](https://github.com/junaiddshaukat/finetune-anywhere/tree/5d4714e1f7c2cc129c87377990a3a58420b62ee3/recipes/json-extractor/data), rather than creating a new dataset. It contains 40 training, 10 validation and 10 held-out examples; the repository describes them as MIT-licensed.

I fine-tuned Qwen/Qwen3-1.7B with Unsloth QLoRA in Google Colab on a Tesla T4. The notebook reports rank 16, alpha 32, three epochs, batch size 1, gradient accumulation 4, a learning rate of 0.0002 and 89.64 seconds of measured training time. I then exported the model as a Q4_K_M GGUF.

## Results

On ten held-out examples, the base model produced 2/10 exact parsed-JSON matches and the fine-tuned adapter produced 7/10. Both used the same 4-bit base, prompts and generation settings; this comparison was made before GGUF export. Ten examples are a small evaluation, so the result shouldn't be treated as a broad benchmark.

For example, given:

> Please procure 7 anti-glare screen protectors. The 24-inch monitors are already installed.

The base model incorrectly marked the request urgent:

```json
{"item": "anti-glare screen protectors", "quantity": 7, "priority": "urgent"}
```

The fine-tuned adapter matched the reference:

```json
{"item": "anti-glare screen protectors", "quantity": 7, "priority": "normal"}
```

It still made mistakes. For a request for five bundles of cable ties, the fine-tuned output omitted “bundles of” from the item, so it did not match the reference exactly. I haven't evaluated the exported GGUF across all ten examples.

## Running locally

I ran the Q4_K_M model with Ollama on my HP EliteBook. The [model is on Hugging Face](https://huggingface.co/justahmed06/qwen3-1.7b-purchase-extractor-gguf), and the [demo video](https://www.linkedin.com/feed/update/urn:li:activity:7532518490122051584/) shows local inference. After creating the local Ollama model as `qwen-json-extractor`, I ran:

```sh
ollama run qwen-json-extractor "Please procure 7 anti-glare screen protectors. The 24-inch monitors are already installed."
```

## Team and credits

Ahmed Nasir ([justahmed06](https://github.com/justahmed06)), working solo as Jazba. Built with the finetune-anywhere starter recipe, Qwen, Unsloth, Google Colab and Ollama.
