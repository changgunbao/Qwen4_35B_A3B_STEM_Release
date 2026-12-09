# Qwen4-35B-A3B STEM Extreme Optimization & Dynamic LoRA Release

This release packages a local STEM inference proxy and a 0.99 MiB GGUF LoRA for Qwen4-35B-A3B. The tuned RTX 5070 Ti Laptop GPU and Ryzen 9 9955HX3D stack measured **78.19 tok/s** in a local decode benchmark. It scored **50/50** on a separate five-problem local holdout and reduced the text/code pair's wall time by **23.6%**. The **15/15 Hell-Bench v2** result came from a Colab G4 run with Route 7.1.

## Project goal: a local STEM tutor

Build a local solver students can ask in natural language. A good answer does more than give the result: it shows why the method applies, makes the key steps easy to follow, and helps the student solve a similar problem on their own. JSON is optional for tutoring; a correct explanation does not become incorrect because it cannot be parsed.

**项目目标：做一个学生用得上的本地解题器。** 题目用自然语言提，答案像好老师一样讲：为什么这么做、关键步骤怎么推、哪里最容易错。JSON 可以方便机器读，但学生不需要一份完美的 JSON。

See [Solver goals and evaluation](docs/solver-goal.md).

---

## Highlights

- **Hardware Max-Speed (`65.49 → 78.19 tok/s`, `+19.4%`)**: Single-CCD0 3D V-Cache pinning (`-t 8 -tb 16 --cpu-mask 0x00005555 --cpu-strict 1 --moe-cache-mib 4096`) on RTX 5070 Ti 12 GB + Ryzen 9 9955HX3D, paired with `DFlash2-Q8_0 (n=4)`.
- **Vision-Safe Mid-Layer LoRA `v4` (`0.99 MB`, `r=8`)**: Hard-freezes shallow vision-fusion layers (`0..10`, protecting attention blocks `blk.3` & `blk.7` 100%) and trains ONLY mid-deep attention blocks (`blk.11 / blk.15 / blk.19`) on a 22-sample, 3-domain zero-leakage On-Policy RFT dataset.
- **Per-request LoRA switching (`src/qwen4_planA_proxy.py`)** uses `POST /lora-adapters` to select scale `0.0` for image requests and `0.5` for text. A switch took about 22 ms in the local benchmark.
- **Plan Ω Visual Code Interpreter + Non-Weight Proxy Upgrades**:
  - Up to 6× crop zoom with coordinate ruler ticks and pixel-symmetry cross-correlation.
  - Python verification with a NumPy `np.trapz` shim, Unicode minus normalization, and timing feedback.
  - Bounded-budget Route 7.1 Red-Blue-Judge adversarial repair & `/deep` dual-path heavy mode.

---

## End-to-End Local RTX 5070 Ti Benchmark (Zero-Leakage Held-Out 5-Problem Suite)

| Problem | Stock `UD-Q4_K_XL` Baseline | `v1:1.0` (`1.97 MB`) | `v2:1.0` (`1.97 MB`) | **`🏆 Final Champion: v4 (0.99 MB) + 8091 Auto (vis=0.0 / txt=0.5)`** |
| :--- | :---: | :---: | :---: | :---: |
| **`01_M1_axial`** (Mechanics Scan) | 10/10 (`314.5s`) | 10/10 (`155.2s`) | ❌ 4/10 (`443.7s`) | **✅ 10/10 (`215.8s`, `-31.4%`)** |
| **`02_M2_torsion`** (Mechanics Scan) | 10/10 (`261.5s`) | 10/10 (`457.3s`) | 10/10 (`326.4s`) | **✅ 10/10 (`302.0s`)** |
| **`06_C1_zju_branch_pump`** (ChemEng Scan) | 10/10 (`241.2s`) | 10/10 (`196.1s`) | 10/10 (`347.9s`) | **✅ 10/10 (`232.6s`, `-3.6%`)** |
| **`HB01_math_diophantine`** (Math) | PASS (`195.8s`) | PASS (`185.6s`) | PASS (`198.9s`) | **🏆 PASS (`176.1s`, `-10.1%`)** |
| **`HB04_perf_2d_conv`** (Perf) | PASS (`333.7s`, `5.15ms`) | PASS (`256.0s`, `4.13ms`) | ❌ FAIL (`291.4s`) | **🏆 PASS (`228.3s`, `-31.6%`, `4.88ms`)** |
| **Multimodal Subtotal (3)** | `30/30` (`817.2s`) | `30/30` (`808.6s`) | `24/30` (`1,118.0s`) | **`30/30` (`750.4s`, `-8.2%`)** |
| **Text/Code Subtotal (2)** | `2/2` (`529.5s`) | `2/2` (`441.6s`, `-16.6%`) | `1/2` (`490.3s`) | **`2/2` (`404.4s`, `-23.6%`)** |
| **Total (5 Problems)** | **50/50** (`1,346.7s`) | **50/50** (`1,250.2s`, `-7.2%`) | 34/50 (`1,608.3s`) | **🏆 50/50 (`1,154.8s`, `-14.2%`)** |

> Full cloud (`Colab G4 RTX PRO 6000 96 GB`) and local ablations, three-tier quantization comparisons, and debugging notes are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

---

## Hell-Bench v3 Follow-Up (50-Problem Local Blind Suite & Repair Ablation)

After the initial release, we ran **347 additional local RTX 5070 Ti evaluations** on an independent 50-problem engineering/math/vision/algorithm suite (**45 original + 5 public rewrites**):

- **Main 5-Group Blind Suite (`seed=42`, no tools, 250 runs)**:
  - **`v4 (0.99 MB, scale=0.5)`** achieved the best overall result: **`41/50 (82.0%)`**, **`40/45` original problems**, **`5/5 (100%)` original algorithms (`HB3-41..45`)**, **`8/8` Vision**, and **`37.27s` median latency** (**`-20.17%`** vs Base `46.69s`), cutting total tokens by `6.0%`.
  - **`v4 (scale=1.0)`** confirmed the over-amplification boundary (`41/50`, but Math dropped to `6/10` and Vision to `7/8`), while `v1 (1.0)` scored `39/50` (`52.67s`) and `v2 (1.0)` scored `40/50` (`53.81s`).
- **Dynamic Routing & Multi-Seed Check**: Request-level switching (`scale=0.0` Vision / `0.5` Text) scored **`12/12`** at `13.66 ms` median switch latency; on the 15-problem `seed=43` stratified retest, `v4_scale05` (`11/15`) again led `base` (`10/15`).
- **Tool-Only vs Red-Blue 2.0 Ablation (`v4_scale05`'s 9 failed items, zero Turn-1 resampling)**:
  - Fixing `max_tokens=4096` thinking truncation (`<think> + content` combined limit in `llama-server`) to `12288` boosted pure sandbox **`Tool-Only`** repair to **`7/9` (`48/50 = 96.0%` combined)** in `1,818.6s` (`108,499` tokens), outperforming same-model **`Red-Blue 2.0` (`6/9`, `47/50`)** due to self-confirmation bias when a same-weight Red critic skips independent simulation.

See the complete sanitized archive in [reports/README.md](reports/README.md), [reports/HELL_BENCH_V3_FINAL_MASTER_REPORT.md](reports/HELL_BENCH_V3_FINAL_MASTER_REPORT.md), and [benchmarks/logs/hell_bench_v3/](benchmarks/logs/hell_bench_v3/track_summary.csv).

---

## Repository Structure

```text
Qwen4_35B_A3B_STEM_Release/
├── README.md                                  # Project overview & quick start (this file)
├── TECHNICAL_REPORT.md                        # Full engineering report (hardware, quant, v1-v4 LoRAs, 12 debugging logs)
├── reports/                                   # Consolidated 4-stage & Hell-Bench v3 evaluation reports (347 local runs)
├── lora_weights/                              # Model card and checksums for Hugging Face adapters
│   ├── README.md                              # Hugging Face Model Card
│   └── SHA256SUMS.txt                          # Verifies v1, v2 and v4 GGUF files
├── src/                                       # Production inference proxy, router, launcher & judge
│   ├── qwen4_planA_proxy.py                   # Port 8091 Plan Ω proxy + 22ms dynamic LoRA hot-switch + Red-Blue-Judge
│   ├── qwen4_dsh_router.py                    # Multi-tier router
│   ├── launch_champion_5070ti.bat             # Windows 1-click launcher (RTX 5070 Ti + 9955HX3D)
│   ├── launch_champion.sh                     # Linux and macOS entry point
│   └── run_hell_bench_pass1.py                # Deterministic Hell-Bench v1 judge
├── benchmarks/                                # Evaluation suites and public logs
│   ├── hell_bench_v1.json
│   ├── hell_bench_v2/                         # 15 frontier problems + verifier + 300-DPI PNGs
│   └── logs/                                  # Public subset of the historical logs
├── tests/                                     # CPU-only and mocked-upstream regression tests
└── training_scripts/                          # Colab G4 training (v1-v4) and local reproduction scripts
```

---

## Quick start

Install Python 3.10 or later and run `python -m pip install -r requirements.txt`. The tuned profile requires a `llama-server` build with Qwen4 multimodal support, DFlash2, MoE expert caching and the flags listed by the launcher's `--dry-run`. The local Windows build used for release checks was `13004` (`a105b1924`).

Put these files in the repository's `models/` directory or pass `--model-dir`:

- Both `Qwen4-35B-A3B-UD-Q4_K_XL-0000*-of-00002.gguf` shards and `mmproj-Qwen4-35B-A3B-BF16.gguf` from [Unsloth's GGUF repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main). The projector appears upstream as `mmproj-BF16.gguf`.
- A Qwen4 DFlash2 Q8_0 draft GGUF named `dflash2-Qwen4-35B-A3B-Q8_0.gguf`. The experiment used `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF`.
- The v4 adapter from the [Hugging Face release](https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA), with the hash in [SHA256SUMS.txt](lora_weights/SHA256SUMS.txt). Put it in `models/` or pass `--lora`. Use `--no-lora` for the base model.

On Windows, run:

```powershell
.\src\launch_champion_5070ti.bat --llama-bin "C:\llama.cpp\llama-server.exe"
```

On Linux or macOS, run:

```bash
bash src/launch_champion.sh --llama-bin /opt/llama.cpp/bin/llama-server
```

Use `--portable` on hardware outside the tuned 9955HX3D setup to omit CCD0 affinity, the MoE cache, and DFlash2. The model must fit the target machine with the selected offload settings. Check your binary and file paths with `--dry-run`. The launcher also accepts `QWEN4_MODEL_DIR`, `QWEN4_LLAMA_BIN`, `QWEN4_LORA_FILE` and `QWEN4_PYTHON`. An activated environment supplies `python` on Windows and `python3` on the shell entry point by default.

Point the client to `http://127.0.0.1:8091/v1`. Prefix the latest user message with `/deep` to request independent Red-Blue-Judge review. The first turn honors a client-supplied `max_tokens`. Internal turns use their own caps for text review (1,536 or 3,072), visual crop review (12,288), Red (2,560) and Blue (4,096).

### Proxy configuration and execution boundary

The launcher enables Plan Ω and request-based LoRA switching. For manual proxy startup use `python src/qwen4_planA_proxy.py --help`. `QWEN4_LORA_SCALE_VISION` and `QWEN4_LORA_SCALE_TEXT` control the scales. With a fixed adapter scale, set `QWEN4_LORA_AUTO=0`. Automatic switching serializes full requests through a single proxy process. A dedicated backend keeps other clients or direct adapter changes from interfering. Use the proxy's `POST /lora-adapters` path for manual changes.

The proxy executes generated Python with the gateway account's privileges by default. Run it on loopback for trusted inputs. Set `QWEN4_PY_EXEC=0` to disable model-generated code and visual cropping. `QWEN4_PY_ISOLATED=1` supplies CPython isolated mode and a reduced environment. It needs the numerical packages installed in the active Python environment. Full file and process isolation requires an OS sandbox or container. The child timeout is `QWEN4_PY_TIMEOUT` seconds (default 20). On POSIX, `QWEN4_PY_MEMORY_MIB` can cap the child's virtual address space. On Linux, `QWEN4_PY_NO_NETWORK=1` starts the child in an `unshare` network namespace and requires user-namespace support. For a trusted browser client, set `QWEN4_CORS_ORIGIN` to its exact origin.

### Reproduce and test

- Run `python src/run_hell_bench_pass1.py --input benchmarks/hell_bench_v1.json --output output/hell_bench_pass1_results.json` for the v1 baseline. Set `--image-dir` for separately stored figures. Its code judges execute model-generated Python, so use a trusted input and runtime.
- The local reproduction scripts accept the same model and binary environment variables. Set `QWEN4_BENCH10_DIR` to your copy of the three engineering scans and optionally `QWEN4_OUTPUT_DIR` for results. The scans are external inputs.
- For Colab training, install `requirements-train.txt` with a CUDA-enabled PyTorch build, a Transformers revision that supports `qwen4_moe`, and the llama.cpp converter dependencies. Set `QWEN4_MODEL_DIR`, `QWEN4_LLAMA_CPP_DIR` and optionally `QWEN4_TRAIN_DIR`, `QWEN4_HB2_DIR`, and `QWEN4_CONVERT_LORA`. The cloud model directory uses a `UD-Q4_K_XL/` subdirectory plus the projector and `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` in the root.
- Run `python training_scripts/g4_phase8_stem_rft_v4_midlayer_mm_final.py --base-model unsloth/Qwen4-35B-A3B --dataset /path/to/v4.jsonl --rank 8 --freeze-until 11`. The JSONL contains a user message and assistant answer per row. To assemble the dataset, place `onpolicy_rft_v3_final.jsonl` and `v4_crossdomain_anchor.jsonl` in the training work directory and omit `--dataset`. The original training trajectories and engineering scans are separate inputs. The dual-track gate requires GGUF weights matching the selected base model.
- Run `python -m pip install -r requirements-dev.txt` and then `python -m pytest`.

The [technical report](TECHNICAL_REPORT.md) indexes the complete experiment archive. The public source release excludes raw files that embed local workstation paths. See [LICENSE](LICENSE) for the Apache-2.0 license.
