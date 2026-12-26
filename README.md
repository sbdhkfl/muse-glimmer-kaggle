# Muse-Glimmer-1.5-30B-abliterated on Kaggle

Serves `mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF` → `Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf` (~15.7 GB, abliteration already baked in) with `llama-server` + a Cloudflare Quick Tunnel.

## Why not the `Llama.from_pretrained(..., filename="abliteration-lora.gguf")` snippet?

`abliteration-lora.gguf` in the model repo is only a **15.5 MB LoRA adapter**, not the model. `Llama.from_pretrained` would try to load it as a standalone GGUF and fail. The pre-baked GGUF above already contains the abliteration, so llama-server loads it directly with no LoRA.

(Exact-QAT alternative: `meta-models/Muse-Glimmer-1.5-30B-GGUF` → `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` plus `--lora abliteration-lora.gguf` from the abliterated repo.)

## Kaggle setup

1. Open a Kaggle notebook.
2. Right sidebar → **Session options**:
   - **Accelerator:** `GPU T4 x2` (or CPU/TPU — the code auto-falls back to a CPU build when there is no GPU)
   - **Internet:** on
3. Paste the two cells below and run them in order (or import `notebook.ipynb`).

### Cell 1 — paste contents of `cell1_setup.sh`

Downloads cloudflared, llama.cpp `b13526` (CUDA 12.8 build if a GPU is present, otherwise CPU build) and the model into `/tmp`.

### Cell 2 — paste contents of `cell2_serve.py`

Starts `llama-server` on `127.0.0.1:8080` (`-c 32768`, model alias `muse-glimmer-1.5-30b-abliterated`) and waits for `/health`, then prints:

```
MUSE_URL: https://xxxx.trycloudflare.com
OpenAI base URL: https://xxxx.trycloudflare.com/v1
```

## Test

```bash
curl https://xxxx.trycloudflare.com/v1/models
curl https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b-abliterated","messages":[{"role":"user","content":"hi"}]}'
```

## Use in OpenCode

Add to `opencode.json` (new URL every run):

```json
"provider": {
  "kaggle-muse": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "Kaggle Muse",
    "options": {
      "baseURL": "https://xxxx.trycloudflare.com/v1",
      "apiKey": "not-needed"
    },
    "models": {
      "muse-glimmer-1.5-30b-abliterated": { "name": "Muse Glimmer 1.5 30B Abliterated" }
    }
  }
}
```

## Notes

- Text-only: image/video (`--mmproj`) and the hybrid SWA KV cache flags still depend on pending upstream llama.cpp PRs; this uses mainline text support only.
- On a TPU v5e-8 session llama.cpp runs on the host CPU (no TPU acceleration); on no-GPU sessions a CPU build is downloaded.
- `/tmp` is wiped between Kaggle sessions, so cell 1 re-downloads (~15.7 GB) each new session. The Quick Tunnel URL changes every run.
- This notebook is single-model; for both models in one session use the combined notebook already in Kaggle (`notebook6014854ab5`).
