# Perplexity Lens

A local, real-time multi-signal writing analyzer that visualizes how language models and AI-text detectors evaluate prose—token by token, sentence by sentence, and structurally—using open-source models on your own hardware.

## Features

1. **Token Perplexity & Burstiness:** Exact per-token negative log-likelihood, probability, vocabulary rank (GLTR), top-5 model predictions, and sentence-level variance over a strided sliding context window (1024–2048 tokens) with chain-rule merging for multi-byte UTF-8 BPE tokens.
2. **Fast-DetectGPT Conditional Curvature ($z$):** Analytical conditional probability curvature computed directly from the full vocabulary logits at each position ($\mu_i$, $\sigma_i^2$), distinguishing context-safe continuations from genuine domain surprises.
3. **Binoculars Cross-Perplexity:** Runs paired Base (observer) and Instruct (performer) causal language models to compute the Binoculars ratio ($\text{PPL}_{\text{base}} / \text{X-PPL}_{\text{inst},\text{base}}$) per document, per sentence, and per token.
4. **Supervised Transformer Classifiers + Attribution:** Runs open-source sequence classifiers at the document level plus per-sentence AI probability shading and leave-one-sentence-out causal impact attribution.
5. **Structural & Cadence Checks:** Flags repeated `[Subject] + modal` sentence skeletons, sentence-length uniformity (CV), low content-word reuse, parallel triads, stock LLM transitions, passive density, and short-snippet (`< 150` words) instability.
6. **Interactive Workspace:** Real-time **red (AI-like / predictable) → white → blue (human-like / surprising)** heatmap across 6 view modes, interactive token inspector, 3-mode sentence profile chart, **Compare A / B** split view, and a pluggable remote compute backend switcher.

## Quick start (Local Node.js + ONNX)

Requires Node.js 18+.

```bash
npm install
npm start
```

Open `http://127.0.0.1:3847` in your browser. Models download once automatically from Hugging Face via `@huggingface/transformers`:

- **LM pairs / baselines:** `SmolLM2-135M` Base + Instruct, `GPT-2` (124M), `DistilGPT-2` (82M)
- **Classifiers:** `ModernBERT-base` AI detector, `Fakespot RoBERTa`, `E5-Small LoRA`

## Optional: Apple Silicon / GPU compute server (`mac-backend/`)

To offload scoring to a dedicated machine (e.g., an Apple Silicon Mac Mini with 32–64 GB unified memory or a CUDA GPU) for full `bfloat16` 7B pairs and `DeBERTa-v3-large`:

```bash
cd mac-backend
chmod +x start_mac.sh
./start_mac.sh
```

Includes `Qwen2.5-7B` Base + Instruct, `Qwen2.5-3B` Base + Instruct, `Falcon-7B` Base + Instruct (paper-spec Binoculars), `Desklib DeBERTa-v3-large` (RAID benchmark leader), `ModernBERT`, `Fakespot RoBERTa`, and a 3-model consensus ensemble.

Then click **Engine: Local** in the bottom-right editor footer, paste the compute server URL (e.g., `http://mac-mini.local:8000`), and click **Connect**. See [mac-backend/README.md](mac-backend/README.md) for details.
