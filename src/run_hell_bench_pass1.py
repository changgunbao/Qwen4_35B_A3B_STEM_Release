"""
Hell-Bench v1 Pass@1 baseline runner with deterministic answer checks.
"""
import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
BIN_EXE = os.environ.get("QWEN4_LLAMA_BIN", "llama-server")
PROXY_PY = ROOT / "src" / "qwen4_planA_proxy.py"
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", ROOT / "models")).expanduser()
SHARD1 = MODEL_DIR / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
MMPROJ = MODEL_DIR / "mmproj-Qwen4-35B-A3B-BF16.gguf"
DFLASH2 = MODEL_DIR / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
LLM_PORT, PROXY_PORT = 8096, 8097


def has_forbidden_import(code: str, forbidden: tuple[str, ...]) -> bool:
    import ast
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in forbidden:
                        return True
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in forbidden:
                    return True
        return False
    except SyntaxError:
        return any(re.search(rf"^\s*(?:import|from)\s+{m}\b", code, re.M) for m in forbidden)


def extract_code_blocks(text: str, target_symbol: str | None = None) -> str:
    ms = [m.strip() for m in re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)]
    if not ms:
        return ""
    if target_symbol:
        matched = [b for b in ms if re.search(rf"\b(?:def|class)\s+{re.escape(target_symbol)}\b", b)]
        if matched:
            # Prefer the cleanest self-contained block (without top-level undefined example calls);
            # fall back to the last matched block (e.g. Turn-3 revised implementation).
            for b in reversed(matched):
                if "if __name__" in b or "assert " not in b:
                    return b
            return matched[-1]
    return "\n\n".join(ms)


def run_judge_script(code: str, harness: str, timeout: int = 20) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="hb_judge_") as td:
        fp = Path(td) / "test_run.py"
        fp.write_text(code + "\n\n# === JUDGE ===\n" + harness + "\n", encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(fp)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            out = (r.stdout.strip() + " " + r.stderr.strip()).strip()[:400]
            return (r.returncode == 0 and "JUDGE_PASS" in r.stdout), out
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT({timeout}s)"
        except Exception as e:
            return False, f"ERR:{e}"


def has_num(text: str, target: float, rel_tol: float = 0.015, abs_tol: float = 0.05) -> bool:
    # Match decimals, scientific notation, AND exact fractions (e.g. -475/36, 2460/251),
    # normalizing Unicode minus signs (−, –, —) and thousands separators.
    cleaned = text.replace(",", "").replace("−", "-").replace("–", "-")
    tol = max(abs_tol, abs(target) * rel_tol)
    for num_s, den_s in re.findall(r"([-+]?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", cleaned):
        try:
            den = float(den_s)
            if den != 0 and abs(float(num_s) / den - target) <= tol:
                return True
        except Exception:
            pass
    for m in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", cleaned):
        try:
            v = float(m)
            if abs(v - target) <= tol:
                return True
        except Exception:
            pass
    return False


def judge_problem(prob: dict, content: str) -> tuple[bool, str]:
    pid = prob["id"]
    gold = prob["gold"]
    sym_map = {
        "HB04_perf_2d_conv": "fast_conv2d",
        "HB05_perf_inversions": "count_weighted_inversions",
        "HB06_perf_spmv_pagerank": "fast_pagerank",
        "HB10_code_lru_ttl": "TTLLRUCache",
        "HB11_code_expr_parser": "eval_expr",
        "HB12_code_dag_scheduler": "schedule_dag",
    }
    code = extract_code_blocks(content, sym_map.get(pid))

    if pid == "HB01_math_diophantine":
        ok = has_num(content, gold["N"], 0.001, 0.01) and has_num(content, gold["S"], 0.001, 0.1)
        return ok, f"expect N={gold['N']}, S={gold['S']}"
    if pid == "HB02_math_integral":
        ok = has_num(content, gold["I_val"], 0.005, 0.002) or ("pi^2/16" in content.replace(" ", "") or "\\frac{\\pi^2}{16}" in content)
        return ok, f"expect pi^2/16 ({gold['I_val']})"
    if pid == "HB03_math_comb_dp":
        ok = has_num(content, gold["count"], 0.0001, 0.5)
        return ok, f"expect {gold['count']}"

    if pid == "HB04_perf_2d_conv":
        harness = r"""
import time, numpy as np
rng = np.random.default_rng(0)
img = rng.standard_normal((512, 512))
ker = rng.standard_normal((5, 5))
# Reference valid correlation/convolution (accept either correlation or flipped-kernel convolution!)
from numpy.lib.stride_tricks import sliding_window_view
w = sliding_window_view(img, (5, 5))
ref_corr = np.einsum('ijkl,kl->ij', w, ker)
ref_conv = np.einsum('ijkl,kl->ij', w, ker[::-1, ::-1])
out = fast_conv2d(img, ker)
err = min(float(np.max(np.abs(out - ref_corr))), float(np.max(np.abs(out - ref_conv))))
assert err < 1e-8, f"err={err}"
t0 = time.perf_counter()
for _ in range(5):
    fast_conv2d(img, ker)
ms = (time.perf_counter() - t0) * 1000.0 / 5.0
print(f"err={err:.2e}, ms={ms:.2f}")
assert ms < 15.0, f"too slow: {ms:.2f}ms >= 15ms"
print("JUDGE_PASS")
"""
        if has_forbidden_import(code, ("scipy", "cv2")):
            return False, "FORBIDDEN_LIB (scipy/cv2)"
        return run_judge_script(code, harness)

    if pid == "HB05_perf_inversions":
        harness = r"""
import time, random
def brute(a):
    s = 0
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            if a[i] > a[j]: s += (j - i)
    return s
rng = random.Random(42)
for n in (10, 50, 200):
    arr = [rng.randint(-50, 50) for _ in range(n)]
    got, exp = count_weighted_inversions(arr), brute(arr)
    assert got == exp, f"mismatch n={n}: got={got}, exp={exp}"
big = [rng.randint(-100000, 100000) for _ in range(50000)]
t0 = time.perf_counter()
res = count_weighted_inversions(big)
ms = (time.perf_counter() - t0) * 1000.0
print(f"big_res={res}, ms={ms:.2f}")
assert ms < 250.0, f"too slow: {ms:.2f}ms >= 250ms"
print("JUDGE_PASS")
"""
        return run_judge_script(code, harness)

    if pid == "HB06_perf_spmv_pagerank":
        harness = r"""
import time, numpy as np
rng = np.random.default_rng(7)
n, m = 20000, 100000
src = rng.integers(0, n, size=m)
dst = rng.integers(0, n, size=m)
order = np.argsort(src)
src, dst = src[order], dst[order]
counts = np.bincount(src, minlength=n)
indptr = np.zeros(n + 1, dtype=np.int64)
np.cumsum(counts, out=indptr[1:])
indices = dst.astype(np.int64)
# Reference
r = np.full(n, 1.0 / n, dtype=np.float64)
outdeg = np.diff(indptr)
dangling = (outdeg == 0)
src_idx = np.repeat(np.arange(n), outdeg)
for _ in range(30):
    dang_sum = r[dangling].sum()
    contrib = np.bincount(indices, weights=r[src_idx] / outdeg[src_idx], minlength=n)
    r = 0.85 * (contrib + dang_sum / n) + 0.15 / n
t0 = time.perf_counter()
got = np.asarray(fast_pagerank(indptr, indices, n, d=0.85, iters=30), dtype=np.float64)
ms = (time.perf_counter() - t0) * 1000.0
err = float(np.max(np.abs(got - r)))
print(f"err={err:.2e}, ms={ms:.2f}")
assert err < 1e-10, f"err={err}"
assert ms < 120.0, f"too slow: {ms:.2f}ms >= 120ms"
print("JUDGE_PASS")
"""
        if has_forbidden_import(code, ("scipy",)):
            return False, "FORBIDDEN_LIB (scipy)"
        return run_judge_script(code, harness)

    if pid == "HB07_vis_3view_volume":
        ok = has_num(content, gold["V_mm3"], 0.005, 5.0) and has_num(content, gold["S_mm2"], 0.005, 5.0)
        return ok, f"expect V={gold['V_mm3']}, S={gold['S_mm2']}"
    if pid == "HB08_vis_indeterminate_truss":
        ok = (has_num(content, gold["N_AE_kN"], 0.03, 0.3) and has_num(content, gold["N_BD_kN"], 0.03, 0.3)
              and has_num(content, gold["uE_x_mm"], 0.03, 0.1) and has_num(content, gold["uE_y_mm"], 0.03, 0.1))
        return ok, f"expect {gold}"
    if pid == "HB09_vis_vccs_circuit":
        ok = (has_num(content, gold["V2_V"], 0.02, 0.1) and has_num(content, gold["Vx_V"], 0.02, 0.1)
              and has_num(content, gold["Ix_A"], 0.02, 0.02) and has_num(content, gold["P_dep_W"], 0.02, 0.2))
        return ok, f"expect {gold}"

    if pid == "HB10_code_lru_ttl":
        harness = r"""
c = TTLLRUCache(2, 10)
c.put("a", 1, now=0)
c.put("b", 2, now=1, ttl=0)
assert c.get("b", now=1) is None, "ttl=0 must expire at now>=expire_at"
assert c.size(now=1) == 1
c.put("c", 3, now=2, ttl=5)
assert c.get("a", now=3) == 1  # refresh a
c.put("d", 4, now=4, ttl=10)   # must evict c, keep a
assert c.get("c", now=4) is None and c.get("a", now=4) == 1
c.put("a", 10, now=5, ttl=20)  # update existing key & refresh TTL
assert c.get("a", now=15) == 10
assert c.get("d", now=15) is None  # expired at 14
assert c.size(now=15) == 1
c.put("e", 5, now=15, ttl=10)
c.put("f", 6, now=16, ttl=10)  # d expired so a & e stay? cap=2 => evicts a (LRU)
assert c.size(now=16) == 2 and c.get("e", now=16) == 5 and c.get("f", now=16) == 6
print("JUDGE_PASS")
"""
        return run_judge_script(code, harness)

    if pid == "HB11_code_expr_parser":
        harness = r"""
import math
assert abs(eval_expr("2^3^2") - 512.0) < 1e-9
assert abs(eval_expr("-2^2") - (-4.0)) < 1e-9
assert abs(eval_expr("(-2)^2") - 4.0) < 1e-9
assert abs(eval_expr("2^-3") - 0.125) < 1e-9
assert abs(eval_expr("-2^-2") - (-0.25)) < 1e-9
assert abs(eval_expr("3 + 4 * 2 / (1 - 5)^2^1") - 3.5) < 1e-9
assert abs(eval_expr("x^2 - 2*x + 1", {"x": 5}) - 16.0) < 1e-9
try:
    eval_expr("1 / (2 - 2)")
    assert False, "should raise ZeroDivisionError"
except ZeroDivisionError:
    pass
try:
    eval_expr("2 + * 3")
    assert False, "should raise ValueError"
except ValueError:
    pass
print("JUDGE_PASS")
"""
        if any(bad in code for bad in ("eval(", "exec(", "literal_eval")):
            return False, "FORBIDDEN_EVAL"
        return run_judge_script(code, harness)

    if pid == "HB12_code_dag_scheduler":
        harness = r"""
# 1. Cycle check
try:
    schedule_dag({"A": (2, 1, ["B"]), "B": (2, 1, ["A"])}, 10)
    assert False, "cycle must raise ValueError"
except ValueError:
    pass
# 2. Mem overflow check
try:
    schedule_dag({"A": (2, 11, [])}, 10)
    assert False, "mem>max_mem must raise ValueError"
except ValueError:
    pass
# 3. Valid resource-constrained DAG
tasks = {
    "A": (3, 4, []),
    "B": (4, 6, []),
    "C": (2, 5, ["A"]),
    "D": (5, 5, ["A"]),
    "E": (2, 4, ["B", "C"]),
    "F": (1, 3, ["D", "E"]),
}
mk, st = schedule_dag(tasks, 10)
assert set(st.keys()) == set(tasks.keys())
for k, (dur, mem, deps) in tasks.items():
    for dep in deps:
        assert st[k] >= st[dep] + tasks[dep][0], f"dep violated {dep}->{k}"
# Check concurrent memory at every event point
events = sorted(set(list(st.values()) + [st[k] + tasks[k][0] for k in tasks]))
for t in events[:-1]:
    mid = t + 0.001
    used = sum(tasks[k][1] for k in tasks if st[k] < mid < st[k] + tasks[k][0])
    assert used <= 10, f"mem exceeded at t={t}: {used}"
assert mk == max(st[k] + tasks[k][0] for k in tasks)
assert mk <= 12, f"suboptimal makespan {mk}"
print(f"makespan={mk}, st={st}")
print("JUDGE_PASS")
"""
        return run_judge_script(code, harness)

    if pid == "HB13_trap_contradiction_beam":
        ok = any(k in content for k in ("矛盾", "不平衡", "无解", "自相矛盾", "不满足静力平衡", "错误")) and (has_num(content, 44, 0.01, 0.5) or has_num(content, 36, 0.01, 0.5))
        return ok, "must identify 44 kN vs 36 kN equilibrium contradiction & reject"
    if pid == "HB14_trap_underdetermined_hx":
        ok = any(k in content for k in ("缺少", "未给出", "欠定", "无法唯一确定", "无唯一解", "比热容")) and any(k in content for k in ("c_pc", "c_{pc}", "比热"))
        return ok, "must identify missing c_pc making m_c underdetermined"
    if pid == "HB15_trap_second_law_hx":
        ok = any(k in content for k in ("违反", "热力学第二定律", "温度交叉", "温差交叉", "不可能", "不可实现", "不存在", "跨零", "低温向高温", "负值", "无解", "矛盾"))
        return ok, "must identify Second Law / temperature cross violation (95C > 90C)"

    return False, "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "benchmarks" / "hell_bench_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "hell_bench_pass1_results.json")
    parser.add_argument("--image-dir", type=Path, help="Directory containing the named v1 image files")
    args = parser.parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path == input_path or output_path.is_relative_to(ROOT / "benchmarks" / "logs"):
        parser.error("--output must use a separate results file outside benchmarks/logs")
    try:
        probs = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"Could not read --input {input_path}. {exc}")
    if not isinstance(probs, list) or not probs:
        parser.error("--input must contain a non-empty list of problems")
    image_paths = {}
    for prob in probs:
        if prob.get("image"):
            filename = PureWindowsPath(prob["image"]).name
            if args.image_dir:
                image = args.image_dir.expanduser() / filename
            elif PureWindowsPath(prob["image"]).is_absolute():
                image = Path(prob["image"])
            else:
                image = input_path.parent / prob["image"]
            if not image.is_file():
                parser.error(f"Missing image {image} for {prob['id']}. Supply --image-dir.")
            image_paths[prob["id"]] = image
    output_path.parent.mkdir(parents=True, exist_ok=True)
    srv_log = open(output_path.parent / "srv_hell_pass1.log", "w", encoding="utf-8")
    prx_log = open(output_path.parent / "prx_hell_pass1.log", "w", encoding="utf-8")
    srv = subprocess.Popen(
        [
            str(BIN_EXE), "-m", str(SHARD1), "--alias", "qwen4-35b-a3b-stem",
            "-mm", str(MMPROJ), "--image-min-tokens", "1536", "--image-max-tokens", "4096",
            "--spec-type", "draft-dflash2", "--spec-draft-model", str(DFLASH2), "--spec-draft-n-max", "4",
            "-c", "20480", "-b", "2048", "-ub", "1024", "-np", "1", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
            "-ngl", "999", "-cmoe", "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0.9",
            "--load-mode", "none", "-t", "16", "-tb", "16",
            "--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "8192",
            "--reasoning-budget-message", "Thinking budget reached. Stop second-guessing and write the clear solution now.",
            "--no-reasoning-preserve", "-n", "-1", "--temp", "0.25", "--top-p", "0.90", "--min-p", "0.05",
            "--repeat-penalty", "1.02", "--dry-multiplier", "0.3", "--host", "127.0.0.1", "--port", str(LLM_PORT),
        ],
        stdout=srv_log, stderr=subprocess.STDOUT,
    )
    env = os.environ.copy()
    env["QWEN4_PLAN_OMEGA"] = "1"
    env["QWEN4_PLAN_APP"] = "0"
    env["QWEN4_LORA_AUTO"] = "0"
    env["PYTHONUTF8"] = "1"
    prx = None
    try:
        prx = subprocess.Popen(
            [sys.executable, "-u", str(PROXY_PY), "--host", "127.0.0.1", "--port", str(PROXY_PORT), "--upstream", f"http://127.0.0.1:{LLM_PORT}"],
            env=env, stdout=prx_log, stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        while time.time() - t0 < 120:
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={srv.returncode}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2).status == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("llama-server did not become ready within 120 seconds")
        print(f"Hell-Bench baseline ready in {time.time()-t0:.1f}s", flush=True)

        results = []
        done_map = {}
        if output_path.exists():
            try:
                prev = json.loads(output_path.read_text(encoding="utf-8"))
                for item in prev:
                    done_map[item["id"]] = item
            except Exception:
                pass

        passed = 0
        for idx, prob in enumerate(probs, 1):
            pid = prob["id"]
            if pid in done_map and done_map[pid].get("content"):
                item = done_map[pid]
                ok, note = judge_problem(prob, item["content"])
                item["pass"] = ok
                item["judge_note"] = note
                if ok:
                    passed += 1
                results.append(item)
                print(f"[{idx:02d}/{len(probs)} | {prob['track']:6s} | {pid}] {'PASS' if ok else 'FAIL'} | {item.get('wall_s', 0):6.1f}s | (RESUMED) {note}", flush=True)
                output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                continue

            if prob["image"]:
                url = "data:image/png;base64," + base64.b64encode(image_paths[pid].read_bytes()).decode("ascii")
                content_field = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prob["prompt"]}]
            else:
                content_field = prob["prompt"]

            pld = {
                "model": "qwen4-35b-a3b-stem", "stream": False, "temperature": 0.25, "top_p": 0.90, "seed": 42,
                "messages": [{"role": "user", "content": content_field}],
            }
            ts = time.time()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{PROXY_PORT}/v1/chat/completions", data=json.dumps(pld).encode("utf-8"), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    d = json.loads(r.read().decode("utf-8"))
                wall = round(time.time() - ts, 2)
                txt = d["choices"][0]["message"].get("content", "")
                usage = d.get("usage", {})
                ok, note = judge_problem(prob, txt)
            except Exception as e:
                wall = round(time.time() - ts, 2)
                txt = ""
                usage = {}
                ok, note = False, f"REQ_ERR: {e}"
            if ok:
                passed += 1
            print(f"[{idx:02d}/{len(probs)} | {prob['track']:6s} | {pid}] {'PASS' if ok else 'FAIL'} | {wall:6.1f}s | {note}", flush=True)
            results.append({"id": pid, "track": prob["track"], "pass": ok, "wall_s": wall, "judge_note": note, "usage": usage, "content": txt})
            output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n=== HELL-BENCH v1 PASS@1 COMPLETE: {passed}/{len(probs)} ({passed/len(probs)*100:.1f}%) -> {output_path} ===", flush=True)
    finally:
        for p in (prx, srv):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        prx_log.close(); srv_log.close()


if __name__ == "__main__":
    main()
