# Perplexity Lens — Mac Mini M4 Pro Compute Backend

Drop-in FastAPI + PyTorch MPS inference server tuned for an Apple Silicon Mac Mini with 64 GB unified memory.

## Models included

**Language model pairs (full `bfloat16` on MPS — zero quantization loss):**
- **Qwen2.5-7B + Qwen2.5-7B-Instruct** (~30 GB unified memory, default)
- **Qwen2.5-3B + Qwen2.5-3B-Instruct** (~12 GB, fastest real-time typing)
- **Falcon-7B + Falcon-7B-Instruct** (~28 GB, exact ICML 2024 Binoculars paper pair)
- **GPT-2 (124M)** (classic baseline)

**Supervised AI-text classifiers:**
- **Desklib DeBERTa-v3-large** (`desklib/ai-text-detector-v1.01`, RAID benchmark leader, default)
- **ModernBERT AI detector** (`AICodexLab/answerdotai-ModernBERT-base-ai-detector`, strict)
- **Fakespot RoBERTa** (`fakespot-ai/roberta-base-ai-text-detection-v1`, balanced)
- **3-Model Ensemble** (runs all three on MPS and averages their probabilities)

## Setup & run on your Mac Mini

Copy the `mac-backend/` folder to your Mac Mini and run:

```bash
cd mac-backend
chmod +x start_mac.sh
./start_mac.sh
```

The script creates a `.venv`, installs dependencies, and prints your Mac Mini's LAN address (for example `http://mac-mini.local:8000` or `http://192.168.1.42:8000`).

Then in **Perplexity Lens** on your Windows PC, click **Engine: Local** in the editor footer, paste that URL, and click **Connect**. The model and classifier dropdowns will automatically switch to the Mac Mini's 7B and DeBERTa models.

> Tip: For the fastest first boot (if you don't want to download 30 GB of 7B weights right away), start with:
> `DEFAULT_LM=qwen2.5-3b-pair ./start_mac.sh`
