Run the fine-tuned POS model locally (Windows)

Files you need
1. Download the complete pos_transaction_finetune folder copied to Google Drive.
2. It must contain:
   pos_transaction_finetune/
     offline_bundle/
       base_model/
         config.json and model weight shards
       adapter/
         adapter_config.json
         adapter_model.safetensors
     results/
       run_evidence.json
3. Put run_pos_offline.py beside offline_bundle, or pass the bundle path with --bundle.

Install dependencies once (while online)
Use Python 3.11 and PowerShell:
  cd C:\pos_transaction_finetune
  py -3.11 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip

Install PyTorch for Windows. For CPU-only inference, use the Windows / Pip / CPU command from:
  https://pytorch.org/get-started/locally/

Then install the Hugging Face packages:
  python -m pip install transformers==4.51.3 tokenizers==0.21.1 peft==0.15.2 accelerate==1.6.0 huggingface_hub==0.34.4 safetensors==0.5.3

Run offline
From the folder containing the script:
  python run_pos_offline.py --bundle "C:\pos_transaction_finetune\offline_bundle"

The script sets Hugging Face offline flags and loads the base model and adapter from local files. It asks for transaction notes interactively; type /exit to quit. It uses CUDA automatically if the installed PyTorch detects an NVIDIA GPU; otherwise it uses CPU. CPU inference is slower and the 1.7B base model in float32 needs substantial RAM (16 GB recommended). A CUDA GPU with about 6 GB or more VRAM is recommended for responsive inference.

You need internet only to install packages/download the Drive folder. Once setup is complete, disconnect internet to test offline inference.

Operational note
Review generated records before saving them to a POS ledger. Recent spot checks found a wrong expense/payment classification and invented supplier names, so the current adapter should be treated as a draft assistant.

This script contains the same system prompt and schema used in the training notebook.
