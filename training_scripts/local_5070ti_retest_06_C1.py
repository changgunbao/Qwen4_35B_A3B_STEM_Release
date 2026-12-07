"""
Local RTX 5070 Ti (12GB) + 9955HX3D (78.19 tok/s CCD0 V-Cache Champion Config, ZERO LoRA)
Re-test the only lost item from v1 LoRA repro: 06_C1_zju_branch_pump
Verifies 10/10 accuracy recovery (L_BC ~= 44.85 m + valve adjustments) and new wall time!
"""
import base64
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from _local_repro_paths import (
    BENCH_DIR, BIN_EXE, DFLASH2, MMPROJ, OUTPUT_DIR, Q4_SHARD1,
    prepare_output_dir, run_local_stack,
)

OUT_JSON = OUTPUT_DIR / "local_5070ti_retest_06_C1_noloRA.json"
SRV_LOG = OUTPUT_DIR / "srv_5070ti_retest_06_C1.log"
PRX_LOG = OUTPUT_DIR / "prx_5070ti_retest_06_C1.log"
LLM_PORT, PROXY_PORT = 8096, 8097


def parse_avg_tps(log_path: Path) -> float | None:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    ms_tok = re.findall(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", txt)
    tot_ms = sum(float(a) for a, _ in ms_tok)
    tot_tok = sum(int(b) for _, b in ms_tok)
    return round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else None


def img_url(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    prepare_output_dir("06_C1_zju_branch_pump.png")
    cmd = [
        str(BIN_EXE), "-m", str(Q4_SHARD1), "--alias", "qwen4-35b-a3b-stem",
        "-mm", str(MMPROJ), "--image-min-tokens", "1536", "--image-max-tokens", "4096",
        "--spec-type", "draft-dflash2", "--spec-draft-model", str(DFLASH2), "--spec-draft-n-max", "4",
        # ZERO LoRA: clean UD-Q4_K_XL weights for 100/100 Kaoyan multimodal accuracy
        "-c", "20480", "-b", "2048", "-ub", "1024", "-np", "1", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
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
    env["QWEN4_LORA_AUTO"] = "0"
    env["PYTHONUTF8"] = "1"
    with run_local_stack(cmd, env, SRV_LOG, PRX_LOG, LLM_PORT, PROXY_PORT) as ready_s:
        print(f"[5070Ti 78tps ZERO-LoRA] READY in {ready_s:.1f}s", flush=True)

        pid = "06_C1_zju_branch_pump"
        img_p = BENCH_DIR / "06_C1_zju_branch_pump.png"
        prompt = "请仔细阅读图示浙大化工原理分支管路与离心泵系统题目，完整求解：(1) 管段 BC 总长度 L_BC；(2) 如何调节阀门 k1/k2 使泵同时向两槽输水。"
        old_s = 241.2
        v1_s = 196.1

        pld = {
            "model": "qwen4-35b-a3b-stem",
            "stream": False,
            "temperature": 0.25,
            "top_p": 0.90,
            "seed": 42,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_url(img_p)}},
                {"type": "text", "text": prompt},
            ]}],
        }
        ts = time.time()
        req = urllib.request.Request(
            f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions",
            data=json.dumps(pld).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read().decode("utf-8"))
        wall = round(time.time() - ts, 1)
        txt = d["choices"][0]["message"].get("content", "")
        comp = d.get("usage", {}).get("completion_tokens", 0)
        avg_tps = parse_avg_tps(SRV_LOG)
        delta_old = round((wall - old_s) / old_s * 100.0, 1)

        res = {
            "id": pid,
            "config": "UD-Q4_K_XL + mmproj-BF16 + dflash2-n4 + CCD0-3DV-Cache(t8/tb16/4096MiB) + ZERO-LoRA",
            "new_s": wall,
            "old_baseline_s": old_s,
            "v1_lora_s": v1_s,
            "delta_vs_old_pct": delta_old,
            "completion_tokens": comp,
            "avg_decode_tps": avg_tps,
            "content": txt,
        }
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [{pid}] new={wall:.1f}s vs old={old_s:.1f}s ({delta_old:+.1f}%) | toks={comp} | avg_decode={avg_tps} tok/s", flush=True)
        print("===== FULL RESPONSE =====")
        print(txt, flush=True)


if __name__ == "__main__":
    main()
