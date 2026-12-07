"""
Local RTX 5070 Ti Final Champion Apples-to-Apples Verification (Remaining 3 Problems):
  01_M1_axial, 02_M2_torsion (auto-switch vis=0.0 + 6x ruler + pitfall hint + zero-retry prelude)
  HB01_math_diophantine (auto-switch txt=0.5 + v4 + fixed max_tokens)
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
    BENCHMARKS,
    adapter_path,
)
import run_hell_bench_pass1 as hb

LORA_V4 = adapter_path("qwen4_stem_rft_v4.gguf")
OUT_JSON = OUTPUT_DIR / "local_5070ti_final_champion_3probs.json"
SRV_LOG = OUTPUT_DIR / "srv_5070ti_final_3p.log"
PRX_LOG = OUTPUT_DIR / "prx_5070ti_final_3p.log"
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
    prepare_output_dir("01_M1_axial.png", "02_M2_torsion.png")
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
        print(f"[5070Ti FINAL CHAMPION (v4 Auto vis=0.0/txt=0.5)] READY in {ready_s:.1f}s", flush=True)

        hb_probs = {p["id"]: p for p in json.loads((BENCHMARKS / "hell_bench_v1.json").read_text(encoding="utf-8"))}
        cases = [
            ("01_M1_axial", BENCH_DIR / "01_M1_axial.png", "请仔细阅读图示材料力学拉压杆系题目，完整求解全部小问并给出明确【最终答案】。", 314.5, None),
            ("02_M2_torsion", BENCH_DIR / "02_M2_torsion.png", "请仔细阅读图示材料力学扭转圆轴题目，完整求解最大切应力 τ_max 与扭转角 φ_CA。", 261.5, None),
            ("HB01_math_diophantine", None, hb_probs["HB01_math_diophantine"]["prompt"], 195.8, hb_probs["HB01_math_diophantine"]),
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

        avg_tps = parse_avg_tps(SRV_LOG)
        print(f"\n=== FINAL CHAMPION 3-PROB COMPLETE | avg_decode={avg_tps} tok/s ===", flush=True)


if __name__ == "__main__":
    main()
