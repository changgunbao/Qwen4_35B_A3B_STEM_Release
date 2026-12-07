"""
Local RTX 5070 Ti Verification of Upgraded 8091 Proxy + v4 (0.99 MB) Dynamic Hot-Switch:
  - Vision requests (06_C1): auto-switch scale=0.0 + 6x crop coordinate ruler + pitfall hint
  - Text/Perf requests (HB04): auto-switch scale=0.5 + zero-retry prelude + bounded Red-Blue (1536/2560) + perf pitfall hint
"""
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

from _local_repro_paths import (
    BENCH_DIR, BIN_EXE, DFLASH2, MMPROJ, OUTPUT_DIR, Q4_SHARD1,
    prepare_output_dir, run_local_stack,
    BENCHMARKS,
    adapter_path,
)
import run_hell_bench_pass1 as hb

LORA_V4 = adapter_path("qwen4_stem_rft_v4.gguf")
OUT_JSON = OUTPUT_DIR / "local_5070ti_v4_upgraded_proxy_verify.json"
SRV_LOG = OUTPUT_DIR / "srv_5070ti_v4_upg.log"
PRX_LOG = OUTPUT_DIR / "prx_5070ti_v4_upg.log"
LLM_PORT, PROXY_PORT = 8096, 8097


def img_url(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    prepare_output_dir("06_C1_zju_branch_pump.png")
    cmd = [
        str(BIN_EXE), "-m", str(Q4_SHARD1), "--alias", "qwen4-35b-a3b-stem",
        "-mm", str(MMPROJ), "--image-min-tokens", "1536", "--image-max-tokens", "4096",
        "--spec-type", "draft-dflash2", "--spec-draft-model", str(DFLASH2), "--spec-draft-n-max", "4",
        "--lora", str(LORA_V4),
        "-c", "20480", "--cache-reuse", "256", "-b", "2048", "-ub", "1024", "-np", "1", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ngl", "999", "-cmoe", "--moe-cache-mib", "4096", "--moe-cache-cpu-share", "0.9",
        "--load-mode", "none", "-t", "8", "-tb", "16", "--cpu-mask", "0x00005555", "--cpu-strict", "1", "--prio", "2",
        "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "8192",
        "--reasoning-budget-message", "Thinking budget reached. Stop second-guessing and write the clear solution now.",
        "--no-reasoning-preserve", "-n", "-1", "--temp", "0.25", "--top-p", "0.90", "--min-p", "0.05",
        "--repeat-penalty", "1.02", "--dry-multiplier", "0.3", "--host", "127.0.0.1", "--port", str(LLM_PORT),
    ]
    env = os.environ.copy()
    env["QWEN4_PLAN_OMEGA"] = "1"
    env["QWEN4_RED_TEAM"] = "auto"
    env["QWEN4_LORA_AUTO"] = "1"
    env["QWEN4_LORA_SCALE_VISION"] = "0.0"
    env["QWEN4_LORA_SCALE_TEXT"] = "0.5"
    env["PYTHONUTF8"] = "1"
    with run_local_stack(cmd, env, SRV_LOG, PRX_LOG, LLM_PORT, PROXY_PORT) as ready_s:
        print(f"[5070Ti Upgraded Proxy + v4 Auto(vis=0.0, txt=0.5)] READY in {ready_s:.1f}s", flush=True)

        hb_probs = {p["id"]: p for p in json.loads((BENCHMARKS / "hell_bench_v1.json").read_text(encoding="utf-8"))}
        cases = [
            ("06_C1_zju_branch_pump", BENCH_DIR / "06_C1_zju_branch_pump.png", "请仔细阅读图示浙大化工原理分支管路与离心泵系统题目，完整求解：(1) 管段 BC 总长度 L_BC；(2) 如何调节阀门 k1/k2 使泵同时向两槽输水。", 241.2, None),
            ("HB04_perf_2d_conv", None, hb_probs["HB04_perf_2d_conv"]["prompt"], 333.7, hb_probs["HB04_perf_2d_conv"]),
        ]
        rows = []
        for pid, img_p, prompt, old_s, hb_obj in cases:
            content_field = [{"type": "image_url", "image_url": {"url": img_url(img_p)}}, {"type": "text", "text": prompt}] if img_p else prompt
            pld = {"model": "qwen4-35b-a3b-stem", "stream": False, "temperature": 0.25, "top_p": 0.90, "seed": 42, "messages": [{"role": "user", "content": content_field}]}
            ts = time.time()
            req = urllib.request.Request(f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions", data=json.dumps(pld).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read().decode("utf-8"))
            wall = round(time.time() - ts, 1)
            txt = d["choices"][0]["message"].get("content", "")
            comp = d.get("usage", {}).get("completion_tokens", 0)
            ok_str = "CHECK_TAIL"
            if hb_obj is not None:
                ok, note = hb.judge_problem(hb_obj, txt)
                ok_str = f"{'PASS' if ok else 'FAIL'} ({note[:80].replace(chr(10), ' ')})"
            delta_pct = round((wall - old_s) / old_s * 100.0, 1)
            print(f"  [{pid:24s}] new={wall:5.1f}s vs old={old_s:5.1f}s ({delta_pct:+5.1f}%) | toks={comp:5d} | {ok_str}", flush=True)
            print(f"     TAIL: {txt[-260:].replace(chr(10), ' ')}", flush=True)
            rows.append({"id": pid, "new_s": wall, "old_s": old_s, "delta_pct": delta_pct, "completion_tokens": comp, "status": ok_str, "content": txt})
            OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== UPGRADED PROXY + V4 AUTO VERIFY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
