"""Shared input and output locations for the local RTX 5070 Ti reproductions."""

import os
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from launch_champion import stop_process

BENCHMARKS = ROOT / "benchmarks"
BENCH_DIR = Path(os.environ.get("QWEN4_BENCH10_DIR", BENCHMARKS / "bench_10")).expanduser()
OUTPUT_DIR = Path(os.environ.get("QWEN4_OUTPUT_DIR", ROOT / "output")).expanduser().resolve()
BIN_EXE = os.environ.get("QWEN4_LLAMA_BIN", "llama-server")
PROXY_PY = SRC / "qwen4_planA_proxy.py"
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", ROOT / "models")).expanduser()
Q4_SHARD1 = MODEL_DIR / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
MMPROJ = MODEL_DIR / "mmproj-Qwen4-35B-A3B-BF16.gguf"
DFLASH2 = MODEL_DIR / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"


def adapter_path(filename: str) -> Path:
    local = MODEL_DIR / filename
    return local if local.is_file() else ROOT / "lora_weights" / filename


def prepare_output_dir(*scans: str):
    missing = [str(BENCH_DIR / name) for name in scans if not (BENCH_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Set QWEN4_BENCH10_DIR to the directory containing:\n" + "\n".join(missing))
    if OUTPUT_DIR.is_relative_to(BENCHMARKS / "logs") or OUTPUT_DIR.is_relative_to(ROOT / "lora_weights"):
        raise ValueError("QWEN4_OUTPUT_DIR must be outside benchmarks/logs and lora_weights")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def run_local_stack(cmd: list[str], env: dict[str, str], srv_path: Path, proxy_path: Path,
                    llm_port: int, proxy_port: int):
    with srv_path.open("w", encoding="utf-8") as srv_log, proxy_path.open("w", encoding="utf-8") as proxy_log:
        srv = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT)
        prx = None
        try:
            prx = subprocess.Popen(
                [sys.executable, "-u", str(PROXY_PY), "--host", "127.0.0.1", "--port", str(proxy_port),
                 "--upstream", f"http://127.0.0.1:{llm_port}"],
                env=env, stdout=proxy_log, stderr=subprocess.STDOUT,
            )
            started = time.monotonic()
            while time.monotonic() - started < 120:
                if srv.poll() is not None:
                    raise RuntimeError(f"llama-server exited with status {srv.returncode}. See {srv_path}.")
                if prx.poll() is not None:
                    raise RuntimeError(f"Proxy exited with status {prx.returncode}. See {proxy_path}.")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/health", timeout=4) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Inference stack startup timed out. See {srv_path} and {proxy_path}.")
            yield time.monotonic() - started
        finally:
            stop_process(prx)
            stop_process(srv)
