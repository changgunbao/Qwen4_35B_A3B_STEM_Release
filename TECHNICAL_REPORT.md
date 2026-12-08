# Qwen4-35B-A3B STEM 本地极限优化与四代 On-Policy RFT LoRA 技术报告

> **发布目录**：`Qwen4_35B_A3B_STEM_Release`
> **硬件平台**：
> - **本地推理机**：NVIDIA RTX 5070 Ti (12 GB VRAM) + AMD Ryzen 9 9955HX3D (Dual-CCD, CCD0 96 MB 3D V-Cache) + 64 GB DDR5 + Windows 11
> - **云端训练/测功机**：Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell 96 GB` + 48-core AMD EPYC, `sm_120` 原生编译 `llama.cpp`)
> **评测口径**：下文记录历史实验。固定种子 A/B、训练语料涉及的云端题目和本地五题留出集应分别解读。原始归档位于 `benchmarks/logs/`。公开源码包省略含本机路径的原始日志。

---

## 1. 核心成果总览（从默认权重到最终毕业版）

| 维度 | 初始默认基线 | 最终毕业版 (`v4 0.99 MB + 8091 动态热切 + CCD0 3D V-Cache`) | 实测提升 |
| :--- | :---: | :---: | :---: |
| **本地 5070 Ti 纯解码速度** | `65.49 tok/s` (`-t 16`, `3584 MiB`) | **`78.19 tok/s`** (`-t 8 -tb 16 --cpu-mask 0x00005555 --moe-cache-mib 4096`) | **`+19.4%`** (显存仅 `11.0 GB`) |
| **本地 5 题零泄漏总分 / 总耗时** | `50/50 (100%)` / `1,346.7s` | **`50/50 (100%)` / `1,154.8s`** (`vis=0.0`, `txt=0.5`) | **零掉分，净省 `191.9s` (`-14.2%`)** |
| **本地纯文本/算法 2 题 (`HB01+HB04`)** | `2/2` / `529.5s` | **`2/2` / `404.4s`** (`HB01` `176.1s`, `HB04` `228.3s` `4.88 ms`) | **🚀 `-23.6%`（双双创历史最快）** |
| **本地考研多模态 3 题 (`01_M1/02_M2/06_C1`)** | `30/30` / `817.2s` | **`30/30` / `750.4s`** (22ms 自动切 `scale=0.0` + 6× 标尺) | **零视觉漂移，净省 `66.8s` (`-8.2%`)** |
| **云端 G4 `Hell-Bench v2` 满贯** | `10/15` (`Pass@1` 无工具) | **`15 / 15 (100%)`** (Route 7.1 红蓝对抗 + `HB2_09` 1500 步状态演化) | **`+5 题` 满贯** |
| **云端 G4 `v4_0.5` 12 题纯文本门禁** | `7/12` (`939.9s`) | **`8 / 12` (`454.6s` 首组冷启)** + 视觉 `0/3 → 1/3` (`HB2_08`) | **`+1 题`（击穿数学硬墙 `HB2_01`）** |
| **云端 G4 单路 / 8 路极限吞吐** | `181.11 tok/s` (无投机) | **`357.31 tok/s`** (`dflash2 n=6`) / **`814.31 tok/s`** (`-np 8`) | **`1.97×` 单路 / `4.50×` 并发** |
| **Mini-AlphaEvolve 算法进化** | `HB2_04` `9.61 ms` | **`3.45 ms`**（比 GPT-6.2 Astra 快 **`8.87×`**；`HB2_10` 快 **`13.43×`**） | **`4× ~ 13.4×` 算子加速** |

---

## 2. 硬件与底层推理引擎极限调优

### 2.1 Ryzen 9 9955HX3D 双 CCD 3D V-Cache 亲和性发现
原始数据：`benchmarks/logs/local_5070ti_speed_ab_123.json`、`benchmarks/logs/local_5070ti_dflash_and_redblue_verify.json`

在 12 GB RTX 5070 Ti 上运行 35.7 GB `UD-Q4_K_XL` 采用 `-cmoe` 混合卸载时，热专家缓存在显存，冷专家在 CPU + DDR5 上实时反量化执行。9955HX3D 的核心陷阱在于**双 CCD 架构**：CCD0 独占 96 MB 3D V-Cache，跨 CCD 通信会触发严重 Infinity Fabric 延迟。

| 配置代号 | 关键参数 | 解码速度 | 显存占用 | 结论 |
| :--- | :--- | :---: | :---: | :--- |
| `cross_ccd_bad` | `-t 16 --cpu-mask 0x55555555 --poll 100` | `~31 tok/s` | — | **严重反优化**：跨 CCD 争抢导致速度腰斩 |
| `base_3584_t16` | `--moe-cache-mib 3584 -t 16` | `65.49 tok/s` | `10,959 MiB` | 旧基线 |
| `moe_4096_t16` | `--moe-cache-mib 4096 -t 16` | `67.34 tok/s` | `~11,000 MiB` | 增大 MoE 显存缓存小幅提速 |
| `threads_t12_4096` | `--moe-cache-mib 4096 -t 12` | `74.96 tok/s` | `~11,000 MiB` | 减少跨 CCD 线程竞争大幅提速 |
| `threads_t8_4096` | `--moe-cache-mib 4096 -t 8` | `77.32 tok/s` | `~11,000 MiB` | 单 CCD 线程数甜区 |
| **`ccd0_vcache_t8_4096`（冠军）** | **`--moe-cache-mib 4096 -t 8 -tb 16 --cpu-mask 0x00005555 --cpu-strict 1`** | **`78.19 tok/s`** | **`11,002 MiB`** | **解码锁定 CCD0 8 个物理大核独占 96 MB 3D V-Cache，Prefill 用 16 线程** |

### 2.2 DFlash2 块并行投机解码（`n_max` 扫描）
- **本地 RTX 5070 Ti**：`n=4`（`58.74 tok/s` 含视觉上下文最佳）≈ `n=6`（`58.48`）> `n=8`（`52.69`）→ 本地固定 **`--spec-draft-n-max 4`**。
- **云端 G4 (96 GB Blackwell)**：`no_spec` `181.11 tok/s` → `n=4` `343.90 tok/s` → **`n=6` `357.31 tok/s`** → **`-np 8` 并发 `814.31 tok/s`**（原始数据：`benchmarks/logs/hb2_g4_phase4_speed_and_q2.json`）。

---

## 3. 三档量化严酷对比：为什么本地 2-bit 反而比 Q4 更慢？

原始数据：`plan_omega_fast_bench10_results.json`、`bench10_q2_k_xl_results.json`、`bench10_iq2_xxs_results.json`、`hell_bench_pass1_results.json`、`hell_bench_q2_k_xl_results.json`

| 量化版本 | 磁盘体积 | 考研 `bench_10` 得分 | `bench_10` 总耗时 | 总生成 Token | 平均解码速度 | `Hell-Bench v1` (前 7 题) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UD-Q4_K_XL`（唯一主力）** | `35.7 GB` | **100 / 100** | **`2,444.0s`** | **`123,928`** | **`55.01 tok/s`** | **6 / 7 (`85.7%`)** |
| `UD-Q2_K_XL` | `25.8 GB` | `~95 / 100` (化工丢 5 分) | `3,053.0s` (`+24.9%`) | `140,903` (`+13.7%`) | `49.08 tok/s` | `4 / 7 (`57.1%`)` |
| `UD-IQ2_XXS` | `21.8 GB` | `~94 / 100` (`01_M1` 切槽错 2 倍) | `2,954.8s` (`+20.9%`) | `142,633` (`+15.1%`) | `52.56 tok/s` | — |

**反直觉根因（三大叠加效应）**：
1. **CPU 反量化开销倒挂**：CPU AVX-512 对 2-bit / IQ2 查表网格的反量化指令密度远高于 Q4_K VNNI 点积；
2. **DFlash2 投机接收率暴跌**：2-bit 权重导致主模型 Logits 漂移，与 `dflash2-Q8_0` 草稿模型失配，接收率从 `37%–51%` 跌至 `28%–40%`；
3. **思维犹豫膨胀**：2-bit 模型不确定性升高，平均多吐 **`+14% ~ +15%`** 废话 Token。
结论：**12 GB 显存 + 64 GB 内存主机死守 `UD-Q4_K_XL`，彻底放弃 Q2/IQ2。**

---

## 4. 四代 On-Policy RFT LoRA 完整进化史（`v1` → `v2` → `v3` → `v4`）

### 4.1 关键架构发现：`Qwen4-35B-A3B` 混合注意力拓扑
在训练 `v4` 时通过检查 GGUF 导出张量与 `hf_device_map` 确认：`Qwen4-35B-A3B` 共 40 层，采用 **Mamba/DeltaNet + 每 4 层 1 个全注意力层**的混合结构（全注意力层索引：`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`）。每个全注意力层包含 `q/k/v/o_proj` 的 `lora_a/lora_b` 共 8 个张量。

### 4.2 四代 LoRA 配方与消融全景表

| 代次 | 权重文件 & 体积 | 训练样本构成（100% On-Policy） | 挂接层 & 张量数 | 核心超参 | 云端 G4 12 题纯文本 (`Hell-Bench v2`) | 本地 5070 Ti 5 题零泄漏实测 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`base`** | 无 (`0 MB`) | — | — | — | `7/12` (`92,384 tok`, `939.9s`) | `50/50` (`1,346.7s`) |
| **`v1`** | `qwen4_cot_compress_rft.gguf` (`1.97 MB`) | 9 条 `HB2` 精简正确代码/性能轨迹 | 前 12 层 (`blk.3/7/11`, `24 tensors`) | `r=16, α=32, lr=3e-5, 3 ep` (~7 步) | `7/12` (`88,180 tok`, `559.9s`, `1.68×`)；7 题子集 `1/7→3/7` (`2.05×`) | **🏆 `50/50` (`1,250.2s`, `-7.2%`)**；纯文本 `-16.6%`，`HB04` `4.13 ms` |
| **`v2`** | `qwen4_stem_rft_v2.gguf` (`1.97 MB`) | 25 条 `HB2` 全赛道轨迹 (`Perf/Code/Trap`) | 前 12 层 (`blk.3/7/11`, `24 tensors`) | `r=16, α=32, lr=3e-5, 3 ep` (~21 步) | **`8/12` 零掉分** (`91,366 tok`, `409.1s` 热 / `868.8s` 冷)；`0.5` 破 `HB2_01` | **❌ `34/50` (`1,608.3s`, `+19.4%`)**：`01_M1` 切槽错 2 倍、`HB04` 失败 |
| **`v3`** | `qwen4_stem_rft_v3.gguf` (`3.28 MB`, 淘汰) | 27 条 `HB2` (`+2` 条 `HB2_04`) | 前 20 层 (`blk.3/7/11/15/19`, `40 tensors`) | `r=16, α=32, lr=2.5e-5, 3 ep` | **❌ 炸炉**：`0.5` `7/12` (`80.9K tok`)，`1.0` `6/12` (`91.8K tok`) | 未部署（云端门禁已淘汰） |
| **`v4` (直挂 `0.5`)** | `qwen4_stem_rft_v4.gguf` (`0.99 MB`) | **22 条三域零泄漏交错语料**：12 最精简 `HB2` + 7 考研留出题 (`03_M3..10_C5`) + 3 `HB1` 留出题 (`HB02/03/07`) | **硬冻结 `0..10`（保护 `blk.3/7` 视觉咽喉），仅中后层 `blk.11/15/19`** (`24 tensors`) | **`r=8, α=16, drop=0.10, wd=0.05, Cosine 1.5e-5, 2 ep`** (`L2=5.65`) | **🏆 `0.5`: `8/12` (`454.6s` 冷启！破 `HB2_01`) + 视觉 `1/3` (`HB2_08` 严格 PASS)**；`1.0`: `6/12` | `01_M1` 修回 `0.0125 mm` (`171.3s`)、`02_M2` `169.4s`、`HB01` `176.3s`，但直挂 `06_C1` 失分 |
| **`🏆 v4 + 8091 动态热切`（最终毕业版）** | `qwen4_stem_rft_v4.gguf` (`0.99 MB`) | 同上 | 网关按是否含 `image_url` **22ms 热切** `scale=0.0` (视觉) / `0.5` (文本) | 配合 6 项不动权重代理优化 | 同上（纯文本 `8/12`） | **🏆 `50/50 (100%)` / `1,154.8s` (`-14.2%`)**；纯文本 **`404.4s` (`-23.6%`)**，多模态 **`750.4s` (`-8.2%`)** |

### 4.3 多模态“水土不服”的架构根因分析
1. **浅层视觉融合咽喉污染**：`mmproj-BF16` 将图像 patch 直接注入第 0 层，**浅层全注意力层（`blk.3`、`blk.7`）**承担细粒度几何空间绑定（如 `01_M1` 切槽是单边还是双边）。`v2` 在 `blk.3/7/11` 上走了 `v1` 3 倍的纯文本梯度步数，引发的 `01_M1` 2 倍截面积误读，竟然与 `UD-IQ2_XXS` 的 2-bit 量化噪声**犯了一模一样的错**，证明该几何边界正处于浅层跨模态注意力的信噪比悬崖。
2. **权重过冲规律**：`v3` (`r=16 × 20层 × 3 ep`) 出现 `scale=0.5 (7/12, 80.9K tok) > scale=1.0 (6/12, 91.8K tok)` 的典型过冲曲线，印证小样本 On-Policy RFT 必须严控 $\|\Delta W\|_F$。
3. **最终工程破局**：`v4` 冻结 `0..10` 层 + 降秩 `r=8` + 三域零泄漏锚定，把纯文本与视觉双双拉回甜区；再通过 `llama-server` 原生 `POST /lora-adapters`（实测 `22.54 ms` 无重启切换）在 `8091` 网关按请求自动切换 `vis=0.0 / txt=0.5`，实现**单实例零妥协毕业**。

---

## 5. 不动权重 8091 代理 (`src/qwen4_planA_proxy.py`) 六大核心优化

1. **22ms 动态 LoRA 热切 (`_sync_dynamic_lora_scale`)**：自动检测请求是否含 `image_url` / `input_image`，带图切 `QWEN4_LORA_SCALE_VISION`（默认 `0.0`），纯文本切 `QWEN4_LORA_SCALE_TEXT`（默认 `0.5`，可随时调为 `1.0 / 1.2`），若后端未挂 LoRA 则静默跳过。
2. **沙箱零返工兼容垫片 (`_PY_COMPAT_PRELUDE` + `_sanitize_py_code`)**：自动修补 NumPy 2.0 移除 `np.trapz` 的报错（映射至 `np.trapezoid`）、自动替换全角负号 `−` / `–`，耗时 `≥ 1500 ms` 自动追加 `[perf_timing]` 反馈给模型。
3. **6× 裁图坐标刻度标尺 (`save_crop`)**：每张 6× 原像素放大图自动在顶部/左侧边缘绘制 `0% / 25% / 50% / 75% / 100%` 蓝色刻度线与原始千分坐标值，辅助几何尺寸与管路拓扑精读。
4. **分轮次输出封顶与红蓝对抗**：非裁图题触发红蓝时直接跳过常规 Turn 2（从 4 轮减为 3 轮）。使用 `llama-server` 原生的 `max_tokens` 限制生成量。发布版的各轮上限见 [README](README.md#quick-start)。
5. **`/deep` 双路径重炮模式**：用户输入含 `/deep` 时自动剥离指令词，注入“解析推导 + 独立 Python 数值/枚举对拍”指令并强制进入独立红蓝沙箱仲裁。
6. **轻量工科/算法避坑提示表 + `--cache-reuse 256`**：按关键词零成本注入 2 行精准核查点，并开启多轮 KV-Cache 前缀复用。

---

## 6. 完整踩坑与调试复盘日志（12 个真实工程坑）

| # | 现象 / 报错 | 根因定位 | 最终修复方案 |
| :---: | :--- | :--- | :--- |
| 1 | `Hell-Bench v1` 判分器误杀 GPT-6.2 Astra | 未兼容 Unicode 负号 `−`、精确分数 `a/b`、文档字符串含 `"scipy"` 误判、多代码块取错块 | 升级 `src/run_hell_bench_pass1.py`：支持分数解析、AST 真实 import 检查、按目标符号提取代码块 |
| 2 | 本地 9955HX3D 绑核后速度暴跌至 `31 tok/s` | `--cpu-mask 0x55555555 -t 16 --poll 100` 跨越双 CCD 引发内存总线争抢 | 改为单 CCD0 掩码 `--cpu-mask 0x00005555 --cpu-strict 1 -t 8 -tb 16` → **`78.19 tok/s`** |
| 3 | `colab upload` 上传 411 MB `dflash2` 被代理重置 | 本地代理长连接超时中断 | 直接在 G4 上从 HF `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF` 2 秒拉取 |
| 4 | G4 加载 `unsloth/Qwen4-35B-A3B` 报 `KeyError: 'qwen4_moe'` | Colab 预装旧版 `transformers` 不含 `qwen4_moe` | 升级 `git+https://github.com/huggingface/transformers.git` 并在子进程运行 |
| 5 | 4-bit `bitsandbytes` 训练直接 95 GiB OOM | `bnb` 未量化 Qwen4 3D 融合 MoE 专家张量 | 改用原生 BF16 + `device_map="auto"` + `gradient_checkpointing` + `expandable_segments:True` |
| 6 | `trl.SFTTrainer` 与 `qwen4_moe` 冲突报错 | `create_compression_mask` 参数签名不兼容 | 弃用 `SFTTrainer`，改用 25 行原生 PyTorch `AdamW` + assistant-only loss 掩码循环 |
| 7 | CPU offload 层训练报 `expected device meta` | 默认全层 LoRA 触及被 offload 的尾部层 | 动态检测 `hf_device_map` 中 `v == 0` 的层传入 `layers_to_transform` |
| 8 | 手动写 `device_map` 把前 12 层放 `"cpu"` 报 `causal_conv1d_fwd Meta tensor` | `qwen4_moe` 的 Mamba `causal_conv1d` 核要求 `device_map="auto"` 托管 CUDA 执行设备 | 改用 `device_map="auto"` 载入前 20 层，仅在 `LoraConfig` 里用 `layers_to_transform >= 11` 精确冻结浅层 |
| 9 | Windows 下 `--lora-scaled D:\...\v4.gguf:0.5` 解析失败 | `D:` 盘符冒号与 `:0.5` 分隔符冲突 | 启动时用 `--lora <全路径>`，随后由网关调用 `POST /lora-adapters` 22ms 动态切倍率 |
| 10 | `02_M2_torsion` 曾触发 600s 超时 | `_RED_TRIGGER_RE` 含 `Traceback`，且视觉 Turn-3 误升级红蓝对抗 | 移除 `Traceback`，仅对 `FAIL/MISMATCH/WRONG_ANSWER/AssertionError` 触发且跳过视觉 Turn-3 |
| 11 | `v4:0.5` 首测 `HB04` 超时 `>600s` | 非裁图题触发红蓝前先跑了完整 Turn 2，加上红/蓝均未封顶 8192 思考，形成 4 轮连跑 | 触发红蓝时直接跳过冗余 Turn 2，并严格限制红/蓝输出上限 |
| 12 | 新版代理 Turn 2/3 报 `HTTP Error 400: Bad Request` | `llama-server` `/v1/chat/completions` 不接受顶层 `reasoning_budget` 及 `reasoning_effort="medium"` | 全部替换为原生支持的 `reasoning_effort="low"/"high"` + 标准 `max_tokens` 封顶 |

---

## 7. 原始实测日志索引（`benchmarks/logs/`）

- **本地硬件与量化**：`local_5070ti_speed_ab_123.json`、`local_5070ti_dflash_and_redblue_verify.json`、`plan_omega_fast_bench10_results.json`、`bench10_q2_k_xl_results.json`、`bench10_iq2_xxs_results.json`、`hell_bench_pass1_results.json`、`hell_bench_q2_k_xl_results.json`
- **本地四代 LoRA 与最终毕业版**：`local_5070ti_lora_v1_repro.json`、`local_5070ti_retest_06_C1_noloRA.json`、`local_5070ti_lora_v2_repro.json`、`local_5070ti_lora_v4_0p5_repro.json`、`local_5070ti_v4_upgraded_proxy_verify.json`、`local_5070ti_final_champion_3probs.json`
- **云端 G4 全阶段 (`Phase 1`–`Phase 8`)**：`hb2_g4_pass1_results.json`、`hb2_g4_redblue_results.json`、`hb2_g4_pass8_results.json`、`hb2_g4_phase3_results.json`、`hb2_g4_phase4_speed_and_q2.json`、`hb2_g4_phase5_lora_ab.json`、`hb2_g4_phase6_results.json`、`hb2_g4_phase7_v3_final_results.json`、`hb2_g4_phase8_v4_final_results.json`
- **外部强基线对照**：`hell_bench_gpt62_astra_results.json`、`hell_bench_gpt62_astra_graded.json`

---

## 8. 后续扩展盲测：`Hell-Bench v3`（50 题 · 347 次本地全量与消融）

发布后在 RTX 5070 Ti 上进一步完成了 50 题独立盲测（45 原创 + 5 公开改写）与 `Tool-Only` vs `Red-Blue 2.0` 消融：
- 详细总报告：[reports/HELL_BENCH_V3_FINAL_MASTER_REPORT.md](reports/HELL_BENCH_V3_FINAL_MASTER_REPORT.md)（[reports/README.md](reports/README.md) 为全四阶段汇总总纲）
- 脱敏统计表与专项数据：`benchmarks/logs/hell_bench_v3/`（`track_summary.csv`、`paired_items.csv`、`statistical_summary.csv`、`dynamic_routing_results.json`、`seed_retest_results.json`、`redblue_v1_results.json`、`redblue_v2_merged_9items.json`）。
