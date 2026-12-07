"""Start the tuned llama-server and its local Plan Ω proxy."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("QWEN4_MODEL_DIR", ROOT / "models"))
    parser.add_argument("--llama-bin", default=os.environ.get("QWEN4_LLAMA_BIN", "llama-server"))
    parser.add_argument("--lora", type=Path, default=os.environ.get("QWEN4_LORA_FILE"))
    parser.add_argument("--no-lora", action="store_true", help="Start with base weights only")
    parser.add_argument("--portable", action="store_true", help="Skip the 9955HX3D, MoE cache and DFlash2 tuning")
    parser.add_argument("--dry-run", action="store_true", help="Print both commands without starting them")
    args = parser.parse_args()
    if args.lora and args.no_lora:
        parser.error("--lora and --no-lora are mutually exclusive")

    models = args.model_dir.expanduser().resolve()
    lora = args.lora
    if not lora and not args.no_lora:
        lora = next((candidate for name in ("qwen4_stem_rft_v4.gguf", "qwen4_cot_compress_rft.gguf")
                     for directory in (models, ROOT / "lora_weights")
                     if (candidate := directory / name).is_file()), None)
    if lora:
        lora = lora.expanduser().resolve()
    shard1 = models / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    shard2 = models / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    mmproj = models / "mmproj-Qwen4-35B-A3B-BF16.gguf"
    draft = models / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    llama_bin = os.path.expanduser(args.llama_bin)
    llm_port = os.environ.get("QWEN4_LLAMA_PORT", "8090")
    proxy_port = os.environ.get("QWEN4_PROXY_PORT", "8091")
    if not llm_port.isdecimal() or not proxy_port.isdecimal() or not (
        0 < int(llm_port) < 65536 and 0 < int(proxy_port) < 65536
    ) or int(llm_port) == int(proxy_port):
        parser.error("QWEN4_LLAMA_PORT and QWEN4_PROXY_PORT must be distinct ports between 1 and 65535")

    llama = [
        llama_bin, "-m", str(shard1), "--alias", "qwen4-35b-a3b-stem",
        "-mm", str(mmproj), "--image-min-tokens", "1536", "--image-max-tokens", "4096",
        "-c", "20480", "--cache-reuse", "256", "-b", "2048", "-ub", "1024", "-np", "1",
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "999",
        "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "8192",
        "--reasoning-budget-message", "Thinking budget reached. Stop second-guessing and write the clear solution now.",
        "--no-reasoning-preserve", "-n", "-1", "--temp", "0.25", "--top-p", "0.90", "--min-p", "0.05",
        "--repeat-penalty", "1.02", "--dry-multiplier", "0.3", "--host", "127.0.0.1", "--port", llm_port,
    ]
    required = [shard1, shard2, mmproj]
    if not args.portable:
        required.append(draft)
        llama += [
            "--spec-type", "draft-dflash2", "--spec-draft-model", str(draft), "--spec-draft-n-max", "4",
            "-cmoe", "--moe-cache-mib", "4096", "--moe-cache-cpu-share", "0.9", "--load-mode", "none",
            "-t", "8", "-tb", "16", "--cpu-mask", "0x00005555", "--cpu-strict", "1", "--prio", "2",
        ]
    if lora:
        required.append(lora)
        llama += ["--lora", str(lora)]

    proxy = [
        sys.executable, "-u", str(ROOT / "src" / "qwen4_planA_proxy.py"), "--host", "127.0.0.1",
        "--port", proxy_port, "--upstream", f"http://127.0.0.1:{llm_port}",
    ]
    env = os.environ.copy()
    for key, value in {
        "QWEN4_PLAN_OMEGA": "1", "QWEN4_PLAN_APP": "0", "QWEN4_RED_TEAM": "auto",
        "QWEN4_LORA_SCALE_VISION": "0.0", "QWEN4_LORA_SCALE_TEXT": "0.5",
    }.items():
        env.setdefault(key, value)
    env["QWEN4_LORA_AUTO"] = env.get("QWEN4_LORA_AUTO", "1") if lora else "0"
    if args.dry_run:
        print(json.dumps({"llama_server": llama, "proxy": proxy}, indent=2))
        return 0
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Model files are missing. Set --model-dir or QWEN4_MODEL_DIR.\n" + "\n".join(missing))
    if not Path(llama_bin).is_file() and not shutil.which(llama_bin):
        parser.error(f"Cannot find {llama_bin}. Set --llama-bin or QWEN4_LLAMA_BIN.")

    backend = gateway = None
    try:
        backend = subprocess.Popen(llama)
        gateway = subprocess.Popen(proxy, env=env)
        while backend.poll() is None and gateway.poll() is None:
            time.sleep(0.25)
        print("llama-server or proxy stopped. See the process output above.", file=sys.stderr)
        return backend.returncode or gateway.returncode or 1
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        parser.exit(1, f"Could not start the Qwen4 stack. {exc}\n")
    finally:
        stop_process(gateway)
        stop_process(backend)


if __name__ == "__main__":
    raise SystemExit(main())
