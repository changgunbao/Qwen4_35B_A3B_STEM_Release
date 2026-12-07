"""Path defaults and local llama-server startup helpers for the Colab scripts."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = Path("/content")
WORK = Path(os.environ.get("QWEN4_TRAIN_DIR", COLAB / "work" if COLAB.is_dir() else ROOT / "output" / "g4")).expanduser().resolve()
V2_DIR = Path(os.environ.get("QWEN4_HB2_DIR", ROOT / "benchmarks" / "hell_bench_v2")).expanduser()
MODELS = Path(os.environ.get("QWEN4_MODEL_DIR", COLAB / "models" if COLAB.is_dir() else ROOT / "models")).expanduser()
LLAMA_CPP = Path(os.environ.get("QWEN4_LLAMA_CPP_DIR", COLAB / "llama.cpp" if COLAB.is_dir() else ROOT / "llama.cpp")).expanduser()
BIN_EXE = os.environ.get("QWEN4_LLAMA_BIN") or shutil.which("llama-server") or str(
    LLAMA_CPP / "build" / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
)
CONVERT_LORA = Path(os.environ.get("QWEN4_CONVERT_LORA", LLAMA_CPP / "convert_lora_to_gguf.py")).expanduser().resolve()
BASE_MODEL = os.environ.get("QWEN4_BASE_MODEL", "unsloth/Qwen4-35B-A3B")
LLM_PORT = int(os.environ.get("QWEN4_LLAMA_PORT", "8096"))


def prepare_work_dir():
    if WORK.is_relative_to(ROOT / "benchmarks" / "logs") or WORK.is_relative_to(ROOT / "lora_weights"):
        raise ValueError("QWEN4_TRAIN_DIR must be outside benchmarks/logs and lora_weights")
    WORK.mkdir(parents=True, exist_ok=True)


def run_worker(worker_path: Path, source: str, *args: str):
    worker_path.write_text(source, encoding="utf-8")
    env = os.environ.copy()
    env.update(QWEN4_TRAIN_DIR=str(WORK), QWEN4_CONVERT_LORA=str(CONVERT_LORA), QWEN4_BASE_MODEL=BASE_MODEL)
    subprocess.run([sys.executable, "-u", str(worker_path), *args], env=env, check=True)


def start_server(cmd: list[str], log_name: str, lora: tuple[Path, float] | None = None):
    if lora is not None:
        cmd += ["--lora", str(lora[0])]
    log = (WORK / log_name).open("w", encoding="utf-8")
    server = None
    try:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"llama-server exited with status {server.returncode}. See {log.name}.")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"llama-server startup timed out. See {log.name}.")
        if lora is not None:
            request = urllib.request.Request(
                f"http://127.0.0.1:{LLM_PORT}/lora-adapters",
                data=json.dumps([{"id": 0, "scale": lora[1]}]).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=5):
                pass
        time.sleep(0.5)
        return server, log
    except BaseException:
        stop_server(server, log)
        raise


def stop_server(server, log):
    try:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    finally:
        log.close()
