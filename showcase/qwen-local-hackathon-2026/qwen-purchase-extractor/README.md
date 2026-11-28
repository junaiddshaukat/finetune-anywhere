# Qwen3 Purchase Request Extractor

A first fine-tuning experiment using the finetune-anywhere starter recipe. It extracts the requested item, quantity and priority from a purchase request as JSON.

## Data and training

The [starter JSON extractor dataset](https://github.com/junaiddshaukat/finetune-anywhere/tree/5d4714e1f7c2cc129c87377990a3a58420b62ee3/recipes/json-extractor/data) contains 40 training, 10 validation and 10 held-out examples. The repository describes the examples as MIT-licensed. This experiment uses the provided recipe rather than a new dataset.

Qwen/Qwen3-1.7B was fine-tuned using Unsloth QLoRA in Google Colab on a Tesla T4. The notebook reports rank 16, alpha 32, three epochs, batch size 1, gradient accumulation 4, learning rate 0.0002, and 89.64 seconds measured training time. It exported a Q4_K_M GGUF.

## Results

On ten held-out examples, exact parsed-JSON matches were 2/10 for the base and 7/10 for the fine-tuned adapter, using the same 4-bit base and generation settings before GGUF export. This is a small evaluation.

Prompt: “Please procure 7 anti-glare screen protectors. The 24-inch monitors are already installed.”

Base: `{"item": "anti-glare screen protectors", "quantity": 7, "priority": "urgent"}`

Fine-tuned: `{"item": "anti-glare screen protectors", "quantity": 7, "priority": "normal"}`

One remaining error: for a request for five bundles of cable ties, the fine-tuned output omitted “bundles of” from the item, so it did not match the reference exactly. Results for the exported GGUF have not been evaluated across all ten examples.

## Local demo

The Q4_K_M model was run locally with Ollama on an HP EliteBook. The [model is available on Hugging Face](https://huggingface.co/justahmed06/qwen3-1.7b-purchase-extractor-gguf); the [public video](https://www.linkedin.com/feed/update/urn:li:activity:7532518490122051584/) shows local inference. The demonstrated local model name was `qwen-json-extractor`:

```sh
ollama run qwen-json-extractor "Please procure 7 anti-glare screen protectors. The 24-inch monitors are already installed."
```

## Team and credits

Ahmed Nasir ([justahmed06](https://github.com/justahmed06)). Built with the finetune-anywhere starter recipe, Qwen, Unsloth, Google Colab and Ollama.
