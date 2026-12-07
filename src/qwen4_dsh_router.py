"""
Qwen4-35B-A3B DSH Auto-Hot-Swap Router (:8091)
==============================================
Lets DeepSeek Harness (DSH) switch seamlessly between:
  1. STEM / Exam Mode (`qwen4-35b-a3b-planA-solver` / `qwen4-35b-a3b-stem`):
     - Auto-loads full-precision UD-Q4_K_XL + mmproj-BF16 + DFlash2-Q8_0 + MoE 3.5G cache (63.8 t/s) on :8090
     - Routes through Plan Ω Visual Code Interpreter proxy on :8092
  2. Uncensored Writing Mode (`qwen4-35b-a3b-heretic`):
     - Auto-loads uncensored Qwen4-35B-A3B-Heretic-IQ4_XS + mtp-Heretic + MoE 3.5G cache (64K) on :8090
     - Direct pure passthrough to :8090 (ZERO STEM/Python prompt injection!)
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROUTER_HOST = "127.0.0.1"
ROUTER_PORT = 8091
LLM_PORT = 8090
OMEGA_PROXY_PORT = 8092

SRC = Path(__file__).resolve().parent
BIN_EXE = os.environ.get("QWEN4_LLAMA_BIN", "llama-server")
PROXY_PY = SRC / "qwen4_planA_proxy.py"
STEM_MODELS = Path(os.environ.get("QWEN4_MODEL_DIR", SRC.parent / "models")).expanduser()
HERETIC_MODELS = Path(os.environ.get("QWEN4_HERETIC_MODEL_DIR", STEM_MODELS)).expanduser()
CORS_ORIGIN = os.environ.get("QWEN4_CORS_ORIGIN", "")

_LOCK = threading.Lock()
_REQUEST_LOCK = threading.Lock()
_CURRENT_MODE: str | None = None  # "stem" or "heretic"
_LLM_PROC: subprocess.Popen | None = None
_PROXY_PROC: subprocess.Popen | None = None


def _build_llm_cmd(mode: str) -> list[str]:
    if mode == "heretic":
        return [
            str(BIN_EXE),
            "-m", str(HERETIC_MODELS / "Qwen4-35B-A3B-Heretic-IQ4_XS.gguf"),
            "--alias", "qwen4-35b-a3b-heretic",
            "--spec-type", "draft-mtp",
            "--spec-draft-model", str(HERETIC_MODELS / "mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"),
            "-c", "65536", "-b", "2048", "-ub", "1024", "-np", "1",
            "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
            "-ngl", "999", "-cmoe", "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0.9",
            "--load-mode", "none", "-t", "16", "-tb", "16", "--poll", "100", "--prio", "2",
            "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "-1",
            "--no-reasoning-preserve", "-n", "-1",
            "--temp", "0.72", "--top-p", "0.90", "--min-p", "0.05",
            "--repeat-penalty", "1.02", "--dry-multiplier", "0.3",
            "--host", "127.0.0.1", "--port", str(LLM_PORT),
        ]
    return [
        str(BIN_EXE),
        "-m", str(STEM_MODELS / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        "--alias", "qwen4-35b-a3b-stem",
        "-mm", str(STEM_MODELS / "mmproj-Qwen4-35B-A3B-BF16.gguf"),
        "--image-min-tokens", "1536", "--image-max-tokens", "4096",
        "--spec-type", "draft-dflash2",
        "--spec-draft-model", str(STEM_MODELS / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"),
        "--spec-draft-n-max", "4",
        "-c", "20480", "-b", "2048", "-ub", "1024", "-np", "1",
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ngl", "999", "-cmoe", "--moe-cache-mib", "4096", "--moe-cache-cpu-share", "0.9",
        "--load-mode", "none", "-t", "8", "-tb", "16",
        "--cpu-mask", "0x00005555", "--cpu-strict", "1",
        "--prio", "2",
        "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "8192",
        "--reasoning-budget-message", "Thinking budget reached. Stop second-guessing and write the clear solution now.",
        "--no-reasoning-preserve", "-n", "-1",
        "--temp", "0.25", "--top-p", "0.90", "--min-p", "0.05",
        "--repeat-penalty", "1.02", "--dry-multiplier", "0.3",
        "--host", "127.0.0.1", "--port", str(LLM_PORT),
    ]


def _ensure_omega_proxy():
    global _PROXY_PROC
    if _PROXY_PROC is not None and _PROXY_PROC.poll() is None:
        return
    env = os.environ.copy()
    env["QWEN4_PLAN_OMEGA"] = "1"
    env["QWEN4_PLAN_APP"] = "0"
    env["QWEN4_LORA_AUTO"] = "0"
    env["PYTHONUTF8"] = "1"
    _PROXY_PROC = subprocess.Popen(
        [sys.executable, "-u", str(PROXY_PY), "--host", "127.0.0.1", "--port", str(OMEGA_PROXY_PORT), "--upstream", f"http://127.0.0.1:{LLM_PORT}"],
        env=env,
    )
    time.sleep(0.8)


def _stop_llm():
    global _LLM_PROC
    if _LLM_PROC is not None:
        try:
            _LLM_PROC.terminate()
            _LLM_PROC.wait(timeout=6)
        except subprocess.TimeoutExpired:
            _LLM_PROC.kill()
            _LLM_PROC.wait()
        _LLM_PROC = None


def ensure_mode(mode: str):
    global _CURRENT_MODE, _LLM_PROC
    with _LOCK:
        if _CURRENT_MODE == mode and _LLM_PROC is not None and _LLM_PROC.poll() is None:
            if mode == "stem":
                _ensure_omega_proxy()
            return
        print(f"[DSH-Router] Switching GPU engine -> {mode.upper()} ...", flush=True)
        _stop_llm()
        t0 = time.time()
        _LLM_PROC = subprocess.Popen(_build_llm_cmd(mode))
        ready = False
        while time.time() - t0 < 120:
            if _LLM_PROC.poll() is not None:
                raise RuntimeError(f"llama-server ({mode}) exited early rc={_LLM_PROC.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2) as health:
                    if health.status == 200:
                        ready = True
                        break
            except OSError:
                pass
            time.sleep(0.5)
        if not ready:
            _stop_llm()
            _CURRENT_MODE = None
            raise RuntimeError(f"llama-server ({mode}) health check timeout")
        _CURRENT_MODE = mode
        print(f"[DSH-Router] {mode.upper()} READY in {time.time()-t0:.1f}s!", flush=True)
        if mode == "stem":
            _ensure_omega_proxy()


def _detect_mode(model_name: str) -> str:
    m = (model_name or "").lower()
    if "heretic" in m or "writer" in m or "write" in m:
        return "heretic"
    return "stem"


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[DSH-Router] {fmt % args}\n")
        sys.stderr.flush()

    def _cors(self):
        if CORS_ORIGIN and self.headers.get("Origin") == CORS_ORIGIN:
            self.send_header("Access-Control-Allow-Origin", CORS_ORIGIN)
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Vary", "Origin")

    def _allow_origin(self):
        origin = self.headers.get("Origin")
        if origin is None or (CORS_ORIGIN and origin == CORS_ORIGIN):
            return True
        self.send_error(403, "Browser origin is not allowed")
        return False

    def do_OPTIONS(self):
        if not self._allow_origin():
            return
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/health"):
            body = json.dumps({"status": "ok", "active_mode": _CURRENT_MODE}).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/v1/models"):
            body = json.dumps({
                "object": "list",
                "data": [
                    {"id": "qwen4-35b-a3b-planA-solver", "object": "model", "owned_by": "local-plan-omega"},
                    {"id": "qwen4-35b-a3b-heretic", "object": "model", "owned_by": "local-heretic"},
                ],
            }).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if not self._allow_origin():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError("Content-Length must be non-negative")
            raw = self.rfile.read(length) if length else b"{}"
            req_obj = json.loads(raw.decode("utf-8"))
            if not isinstance(req_obj, dict) or not isinstance(req_obj.get("model", ""), str):
                raise ValueError("Expected an object with a string model name")
        except Exception as e:
            body = json.dumps({"error": {"message": f"Invalid JSON: {e}"}}).encode("utf-8")
            self.send_response(400)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        model = req_obj.get("model", "")
        mode = _detect_mode(model)
        is_stream = bool(req_obj.get("stream", False))
        if self.path.split("?", 1)[0].rstrip("/") == "/v1/chat/completions":
            req_obj.pop("reasoning_budget", None)
            if req_obj.get("reasoning_effort") not in ("low", "high"):
                req_obj.pop("reasoning_effort", None)
            raw = json.dumps(req_obj).encode("utf-8")

        # A mode switch must not terminate an engine still serving an earlier request.
        with _REQUEST_LOCK:
            self._forward(mode, is_stream, raw)

    def _forward(self, mode: str, is_stream: bool, raw: bytes):
        try:
            ensure_mode(mode)
        except Exception as e:
            body = json.dumps({"error": {"message": f"Hot-swap to {mode} failed: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        target_port = LLM_PORT if mode == "heretic" else OMEGA_PROXY_PORT
        target_url = f"http://127.0.0.1:{target_port}{self.path}"
        up_req = urllib.request.Request(target_url, data=raw, headers={"Content-Type": "application/json"}, method="POST")

        response_started = False
        try:
            with urllib.request.urlopen(up_req, timeout=600) as resp:
                response_started = True
                self.send_response(resp.status)
                self._cors()
                ctype = resp.headers.get("Content-Type", "application/json")
                self.send_header("Content-Type", ctype)
                if is_stream or "text/event-stream" in ctype:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            if response_started:
                self.close_connection = True
                self.log_message("Upstream (%s) response interrupted: %s", mode, e)
                return
            body = json.dumps({"error": {"message": f"Upstream ({mode}) error: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main():
    print("============================================================", flush=True)
    print("  Qwen4 DSH 双主力自动热切换网关 (:8091) 启动中...", flush=True)
    print("  - 选「写题满分版」-> 自动热载 UD-Q4_K_XL + Plan Ω (63.8 t/s)", flush=True)
    print("  - 选「写文章无审查」-> 自动热载 Heretic-IQ4_XS (64K 纯净直连)", flush=True)
    print("============================================================", flush=True)
    try:
        with ThreadingHTTPServer((ROUTER_HOST, ROUTER_PORT), RouterHandler) as srv:
            ensure_mode("stem")
            print(f"[DSH-Router] Listening on http://{ROUTER_HOST}:{ROUTER_PORT}/v1", flush=True)
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _PROXY_PROC:
            _PROXY_PROC.terminate()
        _stop_llm()


if __name__ == "__main__":
    main()
