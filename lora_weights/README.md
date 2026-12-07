---
base_model: unsloth/Qwen4-35B-A3B
library_name: llama.cpp
license: apache-2.0
tags:
  - lora
  - gguf
  - qwen4
  - moe
  - stem
  - reasoning
  - on-policy-rft
  - llama-cpp
---

# Qwen4-35B-A3B STEM On-Policy RFT LoRA Pack (GGUF F16)

These GGUF F16 LoRA adapters for **Qwen4-35B-A3B** were trained on model-generated STEM trajectories that passed the experiment's judges. The table reports the original evaluation runs and distinguishes fixed scales from per-request switching. The adapter files range from **0.99 MiB to 1.97 MiB**.

## Available Adapters

| File | Size | Architecture Scope | Recommended Usage | Cloud `Hell-Bench v2` (12 Text) | Local RTX 5070 Ti (5 Held-Out) |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`qwen4_stem_rft_v4.gguf`** *(Recommended)* | **0.99 MB** | `r=8`, **shallow `0..10` FROZEN**, mid-deep attention **`blk.11 / 15 / 19`** (`24 tensors`) | **`scale=0.5`** for text/code; pair with `scale=0.0` on vision via `/lora-adapters` | **`8/12`** (`454.6s`, breaks `HB2_01`) + Vision `1/3` (`HB2_08`) | **50/50 (`-14.2%`, text `-23.6%`)** with dynamic `0.0/0.5` proxy |
| **`qwen4_cot_compress_rft.gguf`** (`v1`) | 1.97 MB | `r=16`, shallow `blk.3 / 7 / 11` (`24 tensors`) | **`scale=1.0`** standalone (no proxy required) | `7/12` (`559.9s`, `1.68×`) | **50/50 (`-7.2%`, text `-16.6%`)** |
| **`qwen4_stem_rft_v2.gguf`** (`v2`) | 1.97 MB | `r=16`, shallow `blk.3 / 7 / 11` (`24 tensors`) | Research archive (in-distribution text peak, OOD vision drift) | `8/12` (`409.1s` warm / `868.8s` cold) | 34/50 (not recommended for multimodal) |

## Usage with `llama-server`

```bash
# 1. Load adapter at startup (Windows: avoid drive-letter colon collision with --lora-scaled by using --lora + POST /lora-adapters)
llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --lora qwen4_stem_rft_v4.gguf \
  --port 8090

# 2. Dynamically switch scale in ~22ms without restarting (0.5 for text/code, 0.0 for multimodal scans):
curl -X POST http://127.0.0.1:8090/lora-adapters \
  -H "Content-Type: application/json" \
  -d '[{"id": 0, "scale": 0.5}]'
```

Verify the downloaded adapters against [SHA256SUMS.txt](SHA256SUMS.txt). On Linux use `sha256sum -c SHA256SUMS.txt` from this directory. PowerShell users can run `Get-FileHash -Algorithm SHA256 *.gguf` and compare the hashes by filename.
