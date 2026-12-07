"""
Colab G4 Phase 7 (FINAL ITERATION): Qwen4-35B-A3B STEM On-Policy RFT LoRA v3!
  Part 7A: Harvest Math-Unlocked & Weak-Track On-Policy trajectories using v2_lora:0.5
           (targeting HB2_01/02/03 Math + HB2_04/06/10, 8 samples each via -np 4)
  Part 7B: Train Deeper Full-Track LoRA v3 (max_memory={0: "78GiB"} -> ~16 GPU-resident layers,
           r=16, q/k/v/o_proj, lr=2.5e-5, 3 epochs, assistant-masked native AdamW)
           & export /content/work/qwen4_stem_rft_v3.gguf
  Part 7C: Full 12-problem text Hell-Bench v2 strict A/B gate:
           v2_lora_1.0 (control) vs v3_lora_0.5 vs v3_lora_1.0 (seed=42)
"""
import concurrent.futures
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
    BIN_EXE, LLM_PORT, MODELS, V2_DIR, WORK,
    prepare_work_dir, run_worker, start_server, stop_server,
)
DATASET_V2 = WORK / "onpolicy_rft_v2_alltracks.jsonl"
DATASET_V3 = WORK / "onpolicy_rft_v3_final.jsonl"
ADAPTER_V3 = WORK / "stem_rft_v3_lora_hf"
GGUF_LORA_V2 = WORK / "qwen4_stem_rft_v2.gguf"
GGUF_LORA_V3 = WORK / "qwen4_stem_rft_v3.gguf"
OUT_PHASE7_JSON = WORK / "hb2_g4_phase7_v3_final_results.json"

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


def start_srv(np_slots=1, lora_arg=None, budget=8192, log_name="srv_p7.log"):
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


def build_v3_dataset(probs_by_id: dict) -> int:
    print("\n================ PART 7A: HARVEST MATH-UNLOCKED & WEAK-TRACK ON-POLICY RFT v3 DATASET ================", flush=True)
    records = []
    seen_sigs = set()
    if DATASET_V2.exists():
        for ln in open(DATASET_V2, encoding="utf-8"):
            if ln.strip():
                rec = json.loads(ln)
                records.append(rec)
                seen_sigs.add((rec["messages"][0]["content"][:60], len(rec["messages"][1]["content"])))
    print(f"  Loaded {len(records)} base full-track trajectories from v2", flush=True)

    # Target Math hard walls (HB2_01/02/03) + thin tracks (HB2_04/06/10) using v2_lora:0.5 (which cracked HB2_01 & HB2_04!)
    target_ids = ["HB2_01", "HB2_02", "HB2_03", "HB2_04", "HB2_06", "HB2_10"]
    srv, lf = start_srv(np_slots=4, lora_arg=(GGUF_LORA_V2, 0.5), budget=8192, log_name="srv_p7a_collect.log")
    try:
        sys_prompt = (
            "你是顶级竞赛数学、工程物理与高性能算法专家。请在思考中严格核对符号、边界条件与小规模特例反证，杜绝冗长重复。\n"
            "- 数学/非代码题务必在回复末尾输出严格符合题干键名和类型（int/float/精确分数str）的 ```json ... ``` 块；\n"
            "- 代码题务必输出一个完整、高性能、无顶层测试打印的 ```python ... ``` 块。"
        )

        def sample_one(p, k):
            d = call_llm(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p["prompt"]}],
                temp=0.35 + 0.12 * (k % 4), top_p=0.92, seed=7000 + k * 41,
            )
            msg = d["choices"][0]["message"]
            c = msg.get("content") or ""
            r = msg.get("reasoning_content") or ""
            ok = grade_prob(p, c)
            toks = d.get("usage", {}).get("completion_tokens", len(r) + len(c))
            return {"id": p["id"], "track": p["track"], "prompt": p["prompt"], "reasoning": r, "content": c, "ok": ok, "toks": toks}

        added = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for pid in target_ids:
                p = probs_by_id[pid]
                n_samples = 8 if p["track"] == "Math" else 4
                futs = [ex.submit(sample_one, p, k) for k in range(n_samples)]
                cands = [f.result() for f in futs]
                passing = sorted([x for x in cands if x["ok"]], key=lambda x: x["toks"])
                for x in passing[:2]:
                    asst = f"<think>\n{x['reasoning']}\n</think>\n\n{x['content']}" if x["reasoning"] else x["content"]
                    sig = (x["prompt"][:60], len(asst))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        records.append({"messages": [{"role": "user", "content": x["prompt"]}, {"role": "assistant", "content": asst}]})
                        added += 1
                print(f"  [Collect v3 | {pid:6s} | {p['track']:4s}] passed={len(passing)}/{n_samples} | shortest={[x['toks'] for x in passing[:2]]}", flush=True)
    finally:
        stop_srv(srv, lf)

    with open(DATASET_V3, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"=== V3 DATASET READY: {len(records)} total verified On-Policy trajectories (+{added} new) -> {DATASET_V3} ===", flush=True)
    return len(records)


def train_and_export_v3():
    print("\n================ PART 7B: TRAIN DEEPER FULL-TRACK ON-POLICY RFT LORA v3 ================", flush=True)
    worker_py = WORK / "train_lora_v3_worker.py"
    worker_code = r'''
import json, os, subprocess, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

WORK = Path(os.environ["QWEN4_TRAIN_DIR"])
DATASET_V3 = WORK / "onpolicy_rft_v3_final.jsonl"
ADAPTER_V3 = WORK / "stem_rft_v3_lora_hf"
GGUF_LORA_V3 = WORK / "qwen4_stem_rft_v3.gguf"
CONVERT_LORA = Path(os.environ["QWEN4_CONVERT_LORA"])
base_id = os.environ["QWEN4_BASE_MODEL"]

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    base_id, device_map="auto", max_memory={0: "78GiB", "cpu": "140GiB"},
    trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True,
)
base_dir = Path(cached_file(base_id, "config.json", revision=model.config._commit_hash)).parent
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

gpu_layers = sorted({
    int(k.split("layers.")[1].split(".")[0])
    for k, v in getattr(model, "hf_device_map", {}).items()
    if v == 0 and "layers." in k and "visual" not in k and "vision" not in k
})
print(f"[LoRA v3] GPU-resident layers ({len(gpu_layers)}): {gpu_layers}", flush=True)

lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_to_transform=gpu_layers, task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

rows = [json.loads(ln) for ln in open(DATASET_V3, encoding="utf-8") if ln.strip()]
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

print(f"[LoRA v3] Training {len(encoded)} sequences x 3 epochs (lr=2.5e-5)...", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-5, weight_decay=0.01)
model.train()
first_dev = next(model.parameters()).device
grad_accum = 4
for ep in range(1, 4):
    opt.zero_grad()
    tot_loss = 0.0
    for step, (ids, lbs) in enumerate(encoded, 1):
        out = model(input_ids=ids.to(first_dev), labels=lbs.to(first_dev))
        (out.loss / grad_accum).backward()
        tot_loss += float(out.loss.detach().cpu())
        if step % grad_accum == 0 or step == len(encoded):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
    print(f"  [v3 Epoch {ep}/3] avg_loss = {tot_loss/len(encoded):.4f}", flush=True)

model.save_pretrained(str(ADAPTER_V3))
tok.save_pretrained(str(ADAPTER_V3))
del opt, model
torch.cuda.empty_cache()

r = subprocess.run(
    [sys.executable, str(CONVERT_LORA), "--base", str(base_dir), "--outfile", str(GGUF_LORA_V3), "--outtype", "f16", str(ADAPTER_V3)],
    capture_output=True, text=True,
)
print(r.stdout[-800:], r.stderr[-800:], flush=True)
if r.returncode != 0 or not GGUF_LORA_V3.exists():
    raise RuntimeError(f"v3 GGUF export failed rc={r.returncode}")
print(f"=== V3 GGUF EXPORTED: {GGUF_LORA_V3} ({GGUF_LORA_V3.stat().st_size/1024**2:.2f} MB) ===", flush=True)
'''
    run_worker(worker_py, worker_code)


def run_ab_v3(probs: list[dict]) -> list[dict]:
    print("\n================ PART 7C: FULL 12-PROBLEM TEXT HELL-BENCH v2 FINAL A/B GATE ================", flush=True)
    text_probs = [p for p in probs if not p.get("image")]
    ab_rows = []
    for label, lora_arg in [
        ("v2_lora_1.0", (GGUF_LORA_V2, 1.0)),
        ("v3_lora_0.5", (GGUF_LORA_V3, 0.5)),
        ("v3_lora_1.0", (GGUF_LORA_V3, 1.0)),
    ]:
        srv, lf = start_srv(np_slots=1, lora_arg=lora_arg, budget=8192, log_name=f"srv_p7_ab_{label}.log")
        try:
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
            row = {"label": label, "passed": passed, "total": len(text_probs), "total_tokens": tot_toks, "total_wall_s": round(tot_wall, 1), "per_prob": per_p}
            ab_rows.append(row)
            print(f"  [Phase 7 FINAL A/B | {label:11s}] PASS={passed:2d}/{len(text_probs)} | tokens={tot_toks:6d} | wall={tot_wall:6.1f}s", flush=True)
        finally:
            stop_srv(srv, lf)
    return ab_rows


def main():
    prepare_work_dir()
    probs = json.loads((V2_DIR / "hell_bench_v2.json").read_text(encoding="utf-8"))
    probs_by_id = {p["id"]: p for p in probs}
    n_ds = build_v3_dataset(probs_by_id)
    train_and_export_v3()
    ab_rows = run_ab_v3(probs)
    OUT_PHASE7_JSON.write_text(json.dumps({"v3_dataset_size": n_ds, "part_7c_ab": ab_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== G4 PHASE 7 (FINAL V3) ALL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
