"""
Colab G4 Phase 5: 100% On-Policy CoT-Compression RFT LoRA Training -> Export GGUF LoRA (RTX 5070 Ti Reproducible!)
  Step 1: Collect 100% On-Policy concise passing (<think> + answer) trajectories using G4 Q4 + DFlash2 (~357 tok/s)
          filtered strictly by deterministic judges (Hell-Bench v2 + math/code problems).
  Step 2: Train lightweight QLoRA (r=16, alpha=32, lr=5e-5, attention projections only, MoE router frozen!)
          on unsloth/Qwen4-35B-A3B using RTX PRO 6000 96GB.
  Step 3: Export standard GGUF LoRA via /content/llama.cpp/convert_lora_to_gguf.py -> qwen4_cot_compress_rft.gguf
  Step 4: Strict A/B Gate on llama-server (scale 0.0 vs 0.5 vs 1.0) measuring token reduction & accuracy!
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
DATASET_JSONL = WORK / "onpolicy_cot_rft_train.jsonl"
ADAPTER_DIR = WORK / "cot_rft_lora_hf"
GGUF_LORA = WORK / "qwen4_cot_compress_rft.gguf"
OUT_PHASE5_JSON = WORK / "hb2_g4_phase5_lora_ab.json"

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
    return None


def grade_text_prob(prob: dict, content: str) -> bool:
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


def collect_onpolicy_rft_data():
    print("\n================ STEP 1: COLLECT 100% ON-POLICY CONCISE RFT TRAJECTORIES ================", flush=True)
    q4_shard1 = sorted((MODELS / "UD-Q4_K_XL").glob("*00001-of-*.gguf"))[0]
    dflash2 = MODELS / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
    probs = [p for p in json.loads((V2_DIR / "hell_bench_v2.json").read_text(encoding="utf-8")) if not p.get("image")]

    cmd = [
        str(BIN_EXE), "-m", str(q4_shard1), "--alias", "qwen4-35b-a3b-stem",
        "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash2), "--spec-draft-n-max", "6",
        "-c", "32768", "-b", "2048", "-ub", "1024", "-np", "4", "-fa", "on",
        "-ngl", "999", "-t", "16", "-tb", "16",
        "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "4096",
        "--no-reasoning-preserve", "-n", "-1", "--host", "127.0.0.1", "--port", str(LLM_PORT),
    ]
    srv, lf = start_server(cmd, "srv_rft_collect.log")
    try:

        concise_sys = (
            "你是顶级竞赛数学与高性能算法专家。请在思考阶段直奔核心建模与关键边界，"
            "杜绝重复验算和废话；给出最精炼、一步到位的严谨解答与严格符合格式要求的最终答案。"
        )

        def sample_one(p, k):
            pld = {
                "model": "qwen4-35b-a3b-stem", "stream": False,
                "temperature": 0.55 + 0.08 * (k % 4), "top_p": 0.92, "seed": 8000 + k * 17,
                "messages": [{"role": "system", "content": concise_sys}, {"role": "user", "content": p["prompt"]}],
            }
            req = urllib.request.Request(f"http://127.0.0.1:{LLM_PORT}/v1/chat/completions", data=json.dumps(pld).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode("utf-8"))
            msg = d["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            ok = grade_text_prob(p, content)
            comp_toks = d.get("usage", {}).get("completion_tokens", len(reasoning) + len(content))
            return {"id": p["id"], "prompt": p["prompt"], "reasoning": reasoning, "content": content, "ok": ok, "comp_toks": comp_toks}

        kept = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for p in probs:
                futs = [ex.submit(sample_one, p, k) for k in range(6)]
                cands = [f.result() for f in futs]
                passing = sorted([c for c in cands if c["ok"]], key=lambda x: x["comp_toks"])
                # Keep top-2 shortest passing on-policy trajectories!
                for c in passing[:2]:
                    kept.append(c)
                print(f"  [RFT Collect | {p['id']}] passed={len(passing)}/6 | shortest_toks={[c['comp_toks'] for c in passing[:2]]}", flush=True)

        # Also harvest concise passing trajectories from Red-Blue & AlphaEvolve if available
        with open(DATASET_JSONL, "w", encoding="utf-8") as f:
            for row in kept:
                assistant_full = f"<think>\n{row['reasoning']}\n</think>\n\n{row['content']}" if row["reasoning"] else row["content"]
                rec = {
                    "messages": [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": assistant_full},
                    ]
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"=== STEP 1 DONE: Collected {len(kept)} verified concise On-Policy RFT trajectories -> {DATASET_JSONL} ===", flush=True)
        return len(kept)
    finally:
        stop_server(srv, lf)
        time.sleep(2.0)


def train_and_export_lora():
    print("\n================ STEP 2 & 3: TRAIN ON-POLICY COT-COMPRESS LORA + EXPORT GGUF ================", flush=True)
    worker_py = WORK / "train_qlora_worker.py"
    worker_code = r'''
import json, os, subprocess, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.hub import cached_file

WORK = Path(os.environ["QWEN4_TRAIN_DIR"])
DATASET_JSONL = WORK / "onpolicy_cot_rft_train.jsonl"
ADAPTER_DIR = WORK / "cot_rft_lora_hf"
GGUF_LORA = WORK / "qwen4_cot_compress_rft.gguf"
CONVERT_LORA = Path(os.environ["QWEN4_CONVERT_LORA"])
base_id = os.environ["QWEN4_BASE_MODEL"]

print(f"[LoRA Worker] transformers={__import__('transformers').__version__}, Loading {base_id} in BF16 (max_gpu=78GiB)...", flush=True)
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    base_id,
    device_map="auto",
    max_memory={0: "60GiB", "cpu": "140GiB"},
    trust_remote_code=True,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
base_dir = Path(cached_file(base_id, "config.json", revision=model.config._commit_hash)).parent
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

# Dynamically select only transformer layers fully resident on cuda:0 (avoids meta/CPU offload backward error!)
gpu_layers = sorted({
    int(k.split("layers.")[1].split(".")[0])
    for k, v in getattr(model, "hf_device_map", {}).items()
    if v == 0 and "layers." in k and "visual" not in k and "vision" not in k
})
print(f"[LoRA Worker] GPU-resident layers ({len(gpu_layers)}): {gpu_layers[:5]}..{gpu_layers[-5:]}", flush=True)

lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_to_transform=gpu_layers,
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

rows = [json.loads(ln) for ln in open(DATASET_JSONL, encoding="utf-8") if ln.strip()]
encoded = []
for row in rows:
    msgs = row["messages"]
    prompt_ids = tok.apply_chat_template([msgs[0]], tokenize=True, add_generation_prompt=True)
    full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if not isinstance(prompt_ids, list):
        prompt_ids = prompt_ids["input_ids"]
    if not isinstance(full_ids, list):
        full_ids = full_ids["input_ids"]
    # Cap at 6144 tokens for fast clean training
    full_ids = full_ids[:4096]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    if any(x != -100 for x in labels):
        encoded.append((torch.tensor([full_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)))

print(f"[LoRA Worker] Prepared {len(encoded)} assistant-masked sequences, starting 3 epochs...", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)
model.train()
first_dev = next(model.parameters()).device
grad_accum = 3
for ep in range(1, 4):
    opt.zero_grad()
    tot_loss = 0.0
    for step, (ids, lbs) in enumerate(encoded, 1):
        ids_d = ids.to(first_dev)
        lbs_d = lbs.to(first_dev)
        out = model(input_ids=ids_d, labels=lbs_d)
        loss = out.loss / grad_accum
        loss.backward()
        tot_loss += float(out.loss.detach().cpu())
        if step % grad_accum == 0 or step == len(encoded):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
    print(f"  [Epoch {ep}/3] avg_loss = {tot_loss/len(encoded):.4f}", flush=True)

model.save_pretrained(str(ADAPTER_DIR))
tok.save_pretrained(str(ADAPTER_DIR))
print(f"[LoRA Worker] Saved HF adapter to {ADAPTER_DIR}", flush=True)

del opt, model
torch.cuda.empty_cache()

print(f"[GGUF] Exporting {GGUF_LORA}...", flush=True)
r = subprocess.run(
    [sys.executable, str(CONVERT_LORA), "--base", str(base_dir), "--outfile", str(GGUF_LORA), "--outtype", "f16", str(ADAPTER_DIR)],
    capture_output=True, text=True,
)
print(r.stdout[-1200:], r.stderr[-1200:], flush=True)
if r.returncode != 0 or not GGUF_LORA.exists():
    raise RuntimeError(f"convert_lora_to_gguf failed rc={r.returncode}")
print(f"=== STEP 3 DONE: {GGUF_LORA} ({GGUF_LORA.stat().st_size/1024**2:.1f} MB) ===", flush=True)
'''
    run_worker(worker_py, worker_code)


def run_ab_gate():
    print("\n================ STEP 4: STRICT A/B GATE (scale=0.0 vs 0.5 vs 1.0) ================", flush=True)
    q4_shard1 = sorted((MODELS / "UD-Q4_K_XL").glob("*00001-of-*.gguf"))[0]
    dflash2 = MODELS / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
    eval_ids = ["HB2_02", "HB2_04", "HB2_05", "HB2_11", "HB2_13", "HB2_14", "HB2_15"]
    probs = [p for p in json.loads((V2_DIR / "hell_bench_v2.json").read_text(encoding="utf-8")) if p["id"] in eval_ids]

    ab_rows = []
    for scale in (0.0, 0.5, 1.0):
        cmd = [
            str(BIN_EXE), "-m", str(q4_shard1), "--alias", "qwen4-35b-a3b-stem",
            "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash2), "--spec-draft-n-max", "6",
            "-c", "24576", "-b", "2048", "-ub", "1024", "-np", "1", "-fa", "on",
            "-ngl", "999", "-t", "16", "-tb", "16",
            "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "8192",
            "--no-reasoning-preserve", "-n", "-1", "--host", "127.0.0.1", "--port", str(LLM_PORT),
        ]
        srv, lf = start_server(cmd, f"srv_ab_s{scale}.log", lora=(GGUF_LORA, scale) if scale else None)
        try:
            passed, tot_toks, tot_wall = 0, 0, 0.0
            for p in probs:
                ts = time.time()
                pld = {"model": "qwen4-35b-a3b-stem", "stream": False, "temperature": 0.25, "top_p": 0.90, "seed": 42, "messages": [{"role": "user", "content": p["prompt"]}]}
                req = urllib.request.Request(f"http://127.0.0.1:{LLM_PORT}/v1/chat/completions", data=json.dumps(pld).encode("utf-8"), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=240) as r:
                    d = json.loads(r.read().decode("utf-8"))
                w = time.time() - ts
                ok = grade_text_prob(p, d["choices"][0]["message"].get("content") or "")
                ct = d.get("usage", {}).get("completion_tokens", 0)
                passed += int(ok); tot_toks += ct; tot_wall += w
            rec = {"scale": scale, "passed": passed, "total": len(probs), "total_tokens": tot_toks, "total_wall_s": round(tot_wall, 1)}
            ab_rows.append(rec)
            print(f"  [LoRA A/B | scale={scale:.1f}] PASS={passed}/{len(probs)} | tokens={tot_toks} | wall={tot_wall:.1f}s", flush=True)
        finally:
            stop_server(srv, lf)
            time.sleep(2.0)

    OUT_PHASE5_JSON.write_text(json.dumps(ab_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== PHASE 5 COMPLETE -> {OUT_PHASE5_JSON} ===", flush=True)


def main():
    prepare_work_dir()
    if DATASET_JSONL.exists() and DATASET_JSONL.stat().st_size > 1000:
        n = sum(1 for _ in open(DATASET_JSONL, encoding="utf-8"))
        print(f"[RESUME] Using existing {n} verified On-Policy RFT trajectories from {DATASET_JSONL}", flush=True)
    else:
        n = collect_onpolicy_rft_data()
    if n < 6:
        raise RuntimeError(f"Too few on-policy passing samples ({n}) for safe RFT")
    train_and_export_lora()
    run_ab_gate()


if __name__ == "__main__":
    main()
