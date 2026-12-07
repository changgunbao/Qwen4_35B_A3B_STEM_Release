"""Train and export the Phase 8 v4 adapter, then run the text and vision A/B gate."""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from _g4_config import (
    BASE_MODEL, BIN_EXE, CONVERT_LORA, LLM_PORT, MODELS, V2_DIR, WORK,
    prepare_work_dir, run_worker, start_server, stop_server,
)
DATASET_V3 = WORK / "onpolicy_rft_v3_final.jsonl"
ANCHOR_CROSS = WORK / "v4_crossdomain_anchor.jsonl"
DATASET_V4 = WORK / "onpolicy_rft_v4_midlayer.jsonl"
ADAPTER_V4 = WORK / "stem_rft_v4_lora_hf"
GGUF_LORA_V4 = WORK / "qwen4_stem_rft_v4.gguf"
OUT_PHASE8_JSON = WORK / "hb2_g4_phase8_v4_final_results.json"

sys.path.insert(0, str(V2_DIR))
import verify_v2_suite as v2


def extract_py_blocks(text: str) -> list[str]:
    return [m.strip() for m in re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)]


def extract_json_dict(text: str) -> dict | None:
    blocks = re.findall(r"```(?:json)?\s*\n(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        try:
            obj = json.loads(b.replace("−", "-"))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    cands = re.findall(r"\{[^{}]*\}", text.replace("−", "-"), flags=re.DOTALL)
    for c in reversed(cands):
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def grade_prob(prob: dict, content: str) -> bool:
    if prob.get("judge_harness"):
        for b in reversed(extract_py_blocks(content)):
            if not re.search(r"\b(?:def|class)\s+\w+", b):
                continue
            with tempfile.TemporaryDirectory() as td:
                rc, log = v2.run_judge(prob, b, Path(td))
            if rc == 0 and log.strip().endswith("JUDGE_PASS"):
                return True
        return False
    obj = extract_json_dict(content)
    return bool(obj is not None and v2.matches(prob["gold"], obj))


def start_srv(np_slots=1, lora_arg=None, budget=8192, log_name="srv_p8.log"):
    q4_shard1 = sorted((MODELS / "UD-Q4_K_XL").glob("*00001-of-*.gguf"))[0]
    mmproj = (sorted(MODELS.glob("*mmproj*BF16*.gguf")) or sorted(MODELS.glob("*mmproj*.gguf")))[0]
    dflash2 = MODELS / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
    cmd = [
        str(BIN_EXE), "-m", str(q4_shard1), "--alias", "qwen4-35b-a3b-stem",
        "-mm", str(mmproj), "--image-min-tokens", "1536", "--image-max-tokens", "4096",
        "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash2), "--spec-draft-n-max", "6",
        "-c", "32768", "-b", "2048", "-ub", "1024", "-np", str(np_slots), "-fa", "on",
        "-ngl", "999", "-t", "16", "-tb", "16",
        "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", str(budget),
        "--no-reasoning-preserve", "-n", "-1", "--host", "127.0.0.1", "--port", str(LLM_PORT),
    ]
    return start_server(cmd, log_name, lora=lora_arg)


def stop_srv(srv, lf):
    stop_server(srv, lf)
    time.sleep(1.5)


def call_llm(messages, temp=0.25, top_p=0.90, seed=42):
    pld = {"model": "qwen4-35b-a3b-stem", "stream": False, "temperature": temp, "top_p": top_p, "seed": seed, "messages": messages}
    req = urllib.request.Request(f"http://127.0.0.1:{LLM_PORT}/v1/chat/completions", data=json.dumps(pld).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def build_v4_dataset() -> int:
    print("\n================ PART 8A: ASSEMBLE ANTI-OVERFIT 3-DOMAIN V4 DATASET ================", flush=True)
    # 1) Pick the 12 cleanest, shortest verified Hell-Bench v2 trajectories (at most 2 per prompt)
    hb2_raw = []
    if DATASET_V3.exists():
        for ln in open(DATASET_V3, encoding="utf-8"):
            if ln.strip():
                hb2_raw.append(json.loads(ln))
    hb2_raw.sort(key=lambda r: len(r["messages"][1]["content"]))
    hb2_sel, per_prompt = [], {}
    for rec in hb2_raw:
        key = rec["messages"][0]["content"][:80]
        if per_prompt.get(key, 0) < 2:
            per_prompt[key] = per_prompt.get(key, 0) + 1
            hb2_sel.append(rec)
        if len(hb2_sel) >= 12:
            break

    # 2) Add all 10 zero-leakage cross-domain anchors (7 Kaoyan + 3 HB1)
    anchors = []
    if ANCHOR_CROSS.exists():
        for ln in open(ANCHOR_CROSS, encoding="utf-8"):
            if ln.strip():
                anchors.append(json.loads(ln))
    if len(hb2_sel) != 12 or len(anchors) != 10:
        raise ValueError(
            f"Expected 12 selected trajectories from {DATASET_V3} and 10 anchors from {ANCHOR_CROSS}. "
            f"Found {len(hb2_sel)} and {len(anchors)}. Supply the experiment inputs or pass --dataset."
        )

    # Interleave so every grad_accum=4 batch sees mixed domains!
    records = []
    for i in range(max(len(hb2_sel), len(anchors))):
        if i < len(hb2_sel):
            records.append(hb2_sel[i])
        if i < len(anchors):
            records.append(anchors[i])

    with open(DATASET_V4, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"=== V4 DATASET READY: {len(records)} balanced ({len(hb2_sel)} shortest HB2 + {len(anchors)} zero-leakage Kaoyan/HB1 anchors) -> {DATASET_V4} ===", flush=True)
    return len(records)


def train_and_export_v4(dataset: Path, base_model: str, rank: int, freeze_until: int):
    print(f"\n[Phase 8B] Training rank {rank} LoRA. First eligible layer index: {freeze_until}.", flush=True)
    worker_py = WORK / "train_lora_v4_worker.py"
    worker_code = r'''
import json, math, os, subprocess, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

WORK = Path(os.environ["QWEN4_TRAIN_DIR"])
DATASET_V4, base_id = Path(sys.argv[1]), sys.argv[2]
rank, freeze_until = int(sys.argv[3]), int(sys.argv[4])
ADAPTER_V4 = WORK / "stem_rft_v4_lora_hf"
GGUF_LORA_V4 = WORK / "qwen4_stem_rft_v4.gguf"
CONVERT_LORA = Path(os.environ["QWEN4_CONVERT_LORA"])

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# Use battle-tested device_map="auto" (keeps mamba causal_conv1d CUDA execution happy!)
# The default cutoff protects shallow attention layers 3 and 7.
model = AutoModelForCausalLM.from_pretrained(
    base_id, device_map="auto", max_memory={0: "74GiB", "cpu": "140GiB"},
    trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True,
)
base_dir = Path(cached_file(base_id, "config.json", revision=model.config._commit_hash)).parent
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

gpu_layers = sorted({
    int(k.split("layers.")[1].split(".")[0])
    for k, v in getattr(model, "hf_device_map", {}).items()
    if str(v) in ("0", "cuda:0") and "layers." in k and "visual" not in k and "vision" not in k
})
target_layers = [layer for layer in gpu_layers if layer >= freeze_until]
if not target_layers:
    raise ValueError(f"No GPU-resident text layers at or above {freeze_until}. Found {gpu_layers}.")
MID_START, MID_END = min(target_layers), max(target_layers) + 1
print(f"[LoRA v4] GPU-resident={gpu_layers} | cutoff={freeze_until} | LoRA layers={target_layers}", flush=True)

lora_cfg = LoraConfig(
    r=rank, lora_alpha=2 * rank, lora_dropout=0.10, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_to_transform=target_layers, task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

rows = [json.loads(ln) for ln in open(DATASET_V4, encoding="utf-8") if ln.strip()]
encoded = []
for row in rows:
    msgs = row["messages"]
    p_ids = tok.apply_chat_template([msgs[0]], tokenize=True, add_generation_prompt=True)
    f_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if not isinstance(p_ids, list): p_ids = p_ids["input_ids"]
    if not isinstance(f_ids, list): f_ids = f_ids["input_ids"]
    f_ids = f_ids[:4096]
    lbs = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    if any(x != -100 for x in lbs):
        encoded.append((torch.tensor([f_ids], dtype=torch.long), torch.tensor([lbs], dtype=torch.long)))

if not encoded:
    raise ValueError(f"No assistant tokens after truncation in {DATASET_V4}")
epochs = 2
grad_accum = 4
total_opt_steps = max(1, math.ceil(len(encoded) / grad_accum) * epochs)
peak_lr = 1.5e-5
print(f"[LoRA v4] Training {len(encoded)} sequences x {epochs} epochs (r={rank}, cosine peak_lr={peak_lr}, wd=0.05, layers {MID_START}..{MID_END-1})...", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=peak_lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=1e-6)
model.train()
first_dev = next(model.parameters()).device
for ep in range(1, epochs + 1):
    opt.zero_grad()
    tot_loss = 0.0
    for step, (ids, lbs) in enumerate(encoded, 1):
        out = model(input_ids=ids.to(first_dev), labels=lbs.to(first_dev))
        (out.loss / grad_accum).backward()
        tot_loss += float(out.loss.detach().cpu())
        if step % grad_accum == 0 or step == len(encoded):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    print(f"  [v4 Epoch {ep}/{epochs}] avg_loss = {tot_loss/len(encoded):.4f} | lr={sched.get_last_lr()[0]:.2e}", flush=True)

l2_norm = math.sqrt(sum(float(p.detach().float().pow(2).sum().cpu()) for p in model.parameters() if p.requires_grad))
print(f"[LoRA v4] Final trainable weight L2 norm = {l2_norm:.4f}", flush=True)

model.save_pretrained(str(ADAPTER_V4))
tok.save_pretrained(str(ADAPTER_V4))
del opt, model
torch.cuda.empty_cache()

r = subprocess.run(
    [sys.executable, str(CONVERT_LORA), "--base", str(base_dir), "--outfile", str(GGUF_LORA_V4), "--outtype", "f16", str(ADAPTER_V4)],
    capture_output=True, text=True,
)
print(r.stdout[-800:], r.stderr[-800:], flush=True)
if r.returncode != 0 or not GGUF_LORA_V4.exists():
    raise RuntimeError(f"v4 GGUF export failed rc={r.returncode}")
print(f"=== V4 GGUF EXPORTED: {GGUF_LORA_V4} ({GGUF_LORA_V4.stat().st_size/1024**2:.2f} MB) ===", flush=True)
'''
    run_worker(worker_py, worker_code, str(dataset), base_model, str(rank), str(freeze_until))


def run_ab_v4(probs: list[dict]) -> dict:
    print("\n================ PART 8C: DUAL-TRACK FINAL GATE (12 TEXT + 3 VISION HELL-BENCH v2) ================", flush=True)
    text_probs = [p for p in probs if not p.get("image")]
    vis_probs = [p for p in probs if p.get("image")]
    text_rows, vis_rows = [], []

    for label, lora_arg in [
        ("v4_lora_0.5", (GGUF_LORA_V4, 0.5)),
        ("v4_lora_1.0", (GGUF_LORA_V4, 1.0)),
    ]:
        srv, lf = start_srv(np_slots=1, lora_arg=lora_arg, budget=8192, log_name=f"srv_p8_ab_{label}.log")
        try:
            # 1) 12 Text Problems
            passed, tot_toks, tot_wall, per_p = 0, 0, 0.0, []
            for p in text_probs:
                t0 = time.time()
                d = call_llm([{"role": "user", "content": p["prompt"]}], temp=0.25, top_p=0.90, seed=42)
                dt = round(time.time() - t0, 1)
                c = d["choices"][0]["message"].get("content") or ""
                toks = d.get("usage", {}).get("completion_tokens", 0)
                ok = grade_prob(p, c)
                passed += int(ok)
                tot_toks += toks
                tot_wall += dt
                per_p.append({"id": p["id"], "pass": ok, "tokens": toks, "wall_s": dt})
            trow = {"label": label, "passed": passed, "total": len(text_probs), "total_tokens": tot_toks, "total_wall_s": round(tot_wall, 1), "per_prob": per_p}
            text_rows.append(trow)
            print(f"  [Phase 8 TEXT   | {label:11s}] PASS={passed:2d}/{len(text_probs)} | tokens={tot_toks:6d} | wall={tot_wall:6.1f}s", flush=True)

            # 2) 3 Vision Problems (HB2_07, HB2_08, HB2_09)
            vpassed, vtoks, vwall, vper = 0, 0, 0.0, []
            for p in vis_probs:
                img_url = "data:image/png;base64," + base64.b64encode((V2_DIR / p["image"]).read_bytes()).decode("ascii")
                t0 = time.time()
                d = call_llm(
                    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": p["prompt"]}]}],
                    temp=0.25, top_p=0.90, seed=42,
                )
                dt = round(time.time() - t0, 1)
                c = d["choices"][0]["message"].get("content") or ""
                toks = d.get("usage", {}).get("completion_tokens", 0)
                ok = grade_prob(p, c)
                vpassed += int(ok)
                vtoks += toks
                vwall += dt
                vper.append({"id": p["id"], "pass": ok, "tokens": toks, "wall_s": dt})
            vrow = {"label": label, "passed": vpassed, "total": len(vis_probs), "total_tokens": vtoks, "total_wall_s": round(vwall, 1), "per_prob": vper}
            vis_rows.append(vrow)
            print(f"  [Phase 8 VISION | {label:11s}] PASS={vpassed:2d}/{len(vis_probs)} | tokens={vtoks:6d} | wall={vwall:6.1f}s", flush=True)
        finally:
            stop_srv(srv, lf)
    return {"text_12": text_rows, "vision_3": vis_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL, help="Hugging Face model ID or local model directory")
    parser.add_argument("--dataset", type=Path, help="Prepared assistant-only JSONL training input")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank (default: 8)")
    parser.add_argument("--freeze-until", type=int, default=11, help="First eligible layer index (default: 11)")
    args = parser.parse_args()
    if args.rank < 1 or args.freeze_until < 0:
        parser.error("--rank must be positive and --freeze-until must be non-negative")
    dataset = args.dataset.expanduser().resolve() if args.dataset else DATASET_V4
    if args.dataset and not dataset.is_file():
        parser.error(f"--dataset is missing: {dataset}")
    if not args.base_model.strip():
        parser.error("--base-model must name a Hugging Face repository or local model directory")
    if not CONVERT_LORA.is_file():
        parser.error(f"Set QWEN4_CONVERT_LORA to a llama.cpp converter. Missing {CONVERT_LORA}.")
    prepare_work_dir()
    probs = json.loads((V2_DIR / "hell_bench_v2.json").read_text(encoding="utf-8"))
    if args.dataset:
        with dataset.open(encoding="utf-8") as source:
            n_ds = sum(bool(line.strip()) for line in source)
        if not n_ds:
            parser.error(f"--dataset contains no training rows: {dataset}")
    else:
        try:
            n_ds = build_v4_dataset()
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    train_and_export_v4(dataset, args.base_model, args.rank, args.freeze_until)
    ab = run_ab_v4(probs)
    OUT_PHASE8_JSON.write_text(json.dumps({"v4_dataset_size": n_ds, "part_8c_ab": ab}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== G4 PHASE 8 (FINAL V4 VISION-SAFE MID-LAYER) ALL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
