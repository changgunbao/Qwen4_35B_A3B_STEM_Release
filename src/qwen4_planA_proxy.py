"""
Qwen4-35B-A3B "Plan A" Transparent Auto-Python Verification Proxy
=================================================================
Listens on http://127.0.0.1:8091 and forwards to llama-server at http://127.0.0.1:8090.

Why this proxy exists (proven by controlled A/B benchmarks):
1. Strips OpenAI `tools`/`tool_choice` before calling local Qwen4 so the model stays
   in its fast, stable native chat distribution (~50 t/s, zero tool-calling loops).
2. Gently invites the model to append a self-contained ```python verification snippet
   whenever numerical calculation or dimensional verification is needed.
3. Streams Turn 1 live to DeepSeek Harness; if Turn 1 contains a ```python block,
   executes it locally offline (0.1s), streams the stdout inline, and runs a fast (~10s)
   Turn 2 pure-chat cross-check to catch arithmetic, unit, or missed-parameter errors.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_DEEP_COMMAND = re.compile(r"(?i)(?<!\S)/deep(?=\s|$)")

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False

UPSTREAM_BASE = os.environ.get("QWEN4_UPSTREAM", "http://127.0.0.1:8090")
LISTEN_HOST = os.environ.get("QWEN4_PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("QWEN4_PROXY_PORT", "8091"))
PY_TIMEOUT = int(os.environ.get("QWEN4_PY_TIMEOUT", "20"))
PY_EXEC = os.environ.get("QWEN4_PY_EXEC", "1") != "0"
PY_ISOLATED = os.environ.get("QWEN4_PY_ISOLATED", "0") == "1"
PY_NO_NETWORK = os.environ.get("QWEN4_PY_NO_NETWORK", "0") == "1"
PY_MEMORY_MIB = int(os.environ.get("QWEN4_PY_MEMORY_MIB", "0"))
CORS_ORIGIN = os.environ.get("QWEN4_CORS_ORIGIN", "")
ENHANCE_IMAGES = os.environ.get("QWEN4_ENHANCE_IMAGE", "1") != "0"
MULTI_CROP_IMAGES = os.environ.get("QWEN4_MULTI_CROP", "0") == "1"
PLAN_APP_VISION = os.environ.get("QWEN4_PLAN_APP", "0") == "1"
PLAN_OMEGA_VISION = os.environ.get("QWEN4_PLAN_OMEGA", "0") == "1"
LOCAL_KB_DIR = os.environ.get("QWEN4_KB_DIR", str(Path(__file__).resolve().parents[1] / "kb"))

PLAN_APP_PROMPT_STD = (
    "【纯视觉读图任务（严禁开始解题或列计算方程）】\n"
    "请仅作为专业工程制图读图员，逐像素仔细检查图中所有信息并输出简洁结构化清单：\n"
    "1. 题干所有文字与数值参数（特别核对单位、喷淋密度/塔径/标高/压力/流量/材料常数，绝不遗漏任何一行小字）；\n"
    "2. 支座、固定端、截面字母顺序（明确自左向右顺序）；\n"
    "3. 每一个力/外力偶/流向箭头的独立方向：切忌假设“全部同向”，必须逐个单独观察每个箭头尖端朝向；\n"
    "4. 若有斜截面/角度标注，精确描述斜截面倾斜方向、法线方位角与水平/铅垂轴的关系。\n"
    "要求：只输出客观读图清单（300～500字以内），不要进行数值解题。"
)

PLAN_APP_PROMPT_ANTIBIAS = (
    "【反偏置高敏读图复核（严禁解题）】\n"
    "老教材扫描图最容易在 3 处出错：① 把反向外力偶箭头误看成同向；② 把斜截面 15° 方位角正负看反；③ 漏读图旁某行已知数（如喷淋密度/高差）。\n"
    "请你逐个独立核查图中每个箭头的尖端位置、每个尺寸和每一行题干文字，直接列出最严谨的客观读图清单（300～500字以内）。"
)

PLAN_A_SYSTEM_HINT = (
    "\n\n【本地自动 Python 验算规则】\n"
    "若当前问题涉及工程/数学/物理数值计算、符号微积分/微分方程、矩阵运算或单位量纲换算，请在【最终答案】之后附一段简短自包含的 "
    "```python 验算代码（可使用 math/numpy/sympy/scipy/fractions/decimal 及标准库），"
    "用 print() 输出关键中间量、最终符号/数值结果以及量纲与已知条件校核；"
    "严禁在思考过程中用文字反复手算多位数浮点、开方或解方程组，确定物理方程后直接交由 Python/SymPy 精确求解；"
    "若仅为纯文字对话、写作或语言翻译，则无需附带代码块。"
)

PLAN_A_HUMANITIES_HINT = (
    "\n\n【考研文科/英语/政治考场规范】\n"
    "1) 若题目要求在开头汇总客观题答案（如 `1-5` / `17-24`），输出前务必逐题核对开头汇总行与正文各题解析完全一致，严禁涂卡抄错或漏抄字母；\n"
    "2) 政治分析题须紧扣官方教材与最新标准术语，条理清晰、分点凝练，避免错别字或漏字；\n"
    "3) 英语写作与翻译须严守字数红线、语域正式、忠实原意且不留多余括号备选译文。"
)

PLAN_A_VISION_HINT = (
    "\n\n【工程图读图与口径防错纪律】\n"
    "1) 含工程图/示意图时，动笔列方程前请先在脑中或开头逐一核对：每个集中力/外力偶箭头的实际指向（向左/向右、顺时针/逆时针）、"
    "标高与尺寸数字（特别区分 1.5 与 2.0、直径与半径、切槽/空心截面尺寸），避免因读图反号导致整题偏移；\n"
    "2) 若老教材扫描图中斜截面方位角（如 +15° 与 -75°）或极细箭头存在视觉歧义，请在给出主判断结果的同时，简明并列另一可能口径对应的数值并注明图面假设；\n"
    "3) 化工原理传质/吸收/解吸题中，注意严格保持摩尔分率 (x, y) 与摩尔比 (X, Y) 口径一致，切勿在最小气液比与传质单元数之间混用两套口径。"
)

PLAN_OMEGA_VISION_HINT = (
    "\n\n【Plan Ω 视觉代码解释器（冲击 100/100 满分模式）】\n"
    "图片外框已附加 0～1000 归一化坐标标尺（红字为横轴 x，蓝字为纵轴 y，绝不遮挡原图）。\n"
    "你在 ```python 代码块中可直接调用已预装函数（无需 import）：\n"
    "1) `save_crop(name, x1, y1, x2, y2, scale=6)`：把原图 `[x1,y1,x2,y2]`（0~1000）区域做 6 倍原像素高清放大，"
    "**系统会自动把这些 6× 放大图回传给你亲自核对**（最多 4 张），并且**自动对同类符号裁图执行【原图 vs 上下翻转】像素对称互相关校验**，输出客观数学同/反向结论！\n"
    "2) `math / numpy / sympy / scipy` 全部可用。\n"
    "黄金纪律（默认理论最快路径 + 高危视觉白名单升级）：\n"
    "- **默认快路径**：进图已自动裁除四周白边，若图面尺寸、文字与箭头方向已清晰可辨，请**直接在一轮内给出严谨推导、【最终答案】与独立双路径物理守恒 Python/SymPy 验算代码**，无需调用 `save_crop`，保持最快速度！\n"
    "- **仅 3 类高危视觉特征触发 `save_crop` 升级**：当且仅当图中存在 ① 同一杆件/圆轴上有 **≥2 个极细弧形弯箭头**需比对正反，② **复杂分支管路阀门/多液面标高拓扑**，或 ③ **一页扫描件挤着多道题 / 关键小字或角度标注极模糊**无法 100% 确认时，第一轮严禁提前展开完整推导，只用 100 字以内简短列出需核实的局部并立刻输出一段 ```python 调用 `save_crop(...)`（裁切同类箭头请使用相同宽高的紧凑框、少带外部文字标签），把全部深度推导留给拿到 6× 放大图与自动对称校验的第二轮！\n"
    "- **严禁省略 Python 验算**：无论走快路径还是裁图路径，凡涉及工程数值计算，最终解答末尾**必须**附带一段 ```python 独立双路径物理守恒核查代码（外力功=应变能、静力平衡残差=0、胶合面取实际接触腹板宽、双路径柏努利能量闭合与阀门调节前后压头变化验证、传质口径一致）；确认方程后不重复多遍手算，复杂代数化简与浮点计算直接交由 Python/SymPy 输出。"
)

OMEGA_SANDBOX_PRELUDE = r'''
import os, math, json, atexit, time
import numpy as np
if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid
from PIL import Image, ImageDraw, ImageOps, ImageFilter

IMG_PATH = os.environ["OMEGA_IMG_PATH"]
CROP_DIR = os.environ["OMEGA_CROP_DIR"]
_RAW_IMG = Image.open(IMG_PATH).convert("RGB")
IMG_W, IMG_H = _RAW_IMG.size
_SAVED_CROPS = []

def save_crop(name, x1, y1, x2, y2, scale=6):
    if len(_SAVED_CROPS) >= 4:
        return
    x1, x2 = max(0, min(1000, float(x1))), max(0, min(1000, float(x2)))
    y1, y2 = max(0, min(1000, float(y1))), max(0, min(1000, float(y2)))
    if x2 <= x1 or y2 <= y1:
        print(f"[save_crop skip] invalid box {name}: {x1},{y1},{x2},{y2}")
        return
    px1, py1 = int(round(IMG_W * x1 / 1000.0)), int(round(IMG_H * y1 / 1000.0))
    px2, py2 = int(round(IMG_W * x2 / 1000.0)), int(round(IMG_H * y2 / 1000.0))
    raw_crop = _RAW_IMG.crop((px1, py1, max(px1 + 4, px2), max(py1 + 4, py2)))
    cw, ch = raw_crop.size
    eff_scale = min(float(scale), 560.0 / max(1, max(cw, ch)))
    crop = raw_crop
    if eff_scale > 1.05:
        crop = crop.resize((int(round(cw * eff_scale)), int(round(ch * eff_scale))), Image.Resampling.LANCZOS)
    crop = ImageOps.autocontrast(crop, cutoff=0.5).filter(ImageFilter.UnsharpMask(radius=1.0, percent=130, threshold=1))
    bar_h, left_w = 34, 28
    out = Image.new("RGB", (crop.size[0] + left_w, crop.size[1] + bar_h), (245, 245, 245))
    out.paste(crop, (left_w, bar_h))
    d = ImageDraw.Draw(out)
    d.text((left_w + 4, 4), f"{name} [{int(x1)},{int(y1)}-{int(x2)},{int(y2)}] ({eff_scale:.1f}x)", fill=(180, 20, 20))
    # Subtle coordinate ruler ticks (0%, 25%, 50%, 75%, 100%) on top & left margins for exact geometry reading
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = left_w + int(round((crop.size[0] - 1) * frac))
        ty = bar_h + int(round((crop.size[1] - 1) * frac))
        xv = int(round(x1 + (x2 - x1) * frac))
        yv = int(round(y1 + (y2 - y1) * frac))
        d.line([(tx, bar_h - 6), (tx, bar_h)], fill=(20, 90, 190), width=1)
        if frac < 0.95:
            d.text((tx + 1, bar_h - 16), str(xv), fill=(20, 90, 190))
        d.line([(left_w - 6, ty), (left_w, ty)], fill=(20, 90, 190), width=1)
        if frac < 0.95:
            d.text((2, ty + 1), str(yv), fill=(20, 90, 190))
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(name))[:32]
    fpath = os.path.join(CROP_DIR, f"{len(_SAVED_CROPS):02d}_{safe}.png")
    out.save(fpath, "PNG")
    _SAVED_CROPS.append((str(name), fpath, raw_crop))
    print(f"[CROP SAVED] {name}: raw={cw}x{ch} -> {crop.size[0]}x{crop.size[1]} ({eff_scale:.1f}x)")

def _best_shift_corr(P, Q, max_dy=8, max_dx=8):
    best = -1.0
    ph, pw = P.shape
    qh, qw = Q.shape
    for dy in range(-max_dy, max_dy + 1, 1):
        y1p, y2p = max(0, dy), min(ph, qh + dy)
        y1q, y2q = y1p - dy, y2p - dy
        if y2p - y1p < 16:
            continue
        for dx in range(-max_dx, max_dx + 1, 1):
            x1p, x2p = max(0, dx), min(pw, qw + dx)
            x1q, x2q = x1p - dx, x2p - dx
            if x2p - x1p < 16:
                continue
            p_sub = P[y1p:y2p, x1p:x2p]
            q_sub = Q[y1q:y2q, x1q:x2q]
            pm = p_sub - p_sub.mean()
            qm = q_sub - q_sub.mean()
            denom = float(np.linalg.norm(pm) * np.linalg.norm(qm))
            if denom < 1e-6:
                continue
            c = float((pm * qm).sum() / denom)
            if c > best:
                best = c
    return best

def _prep_center_ink(pil_img, trim_y=0.12):
    g = 255.0 - np.asarray(pil_img.convert("L"), dtype=np.float32)
    h, w = g.shape
    y0, y1 = int(h * trim_y), int(h * (1.0 - trim_y))
    if y1 - y0 >= 16:
        g = g[y0:y1, :]
    row_p50 = np.percentile(g, 50, axis=1, keepdims=True)
    g = np.maximum(0.0, g - row_p50)
    im_s = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize((48, 48), Image.Resampling.BILINEAR)
    arr = np.asarray(im_s, dtype=np.float32)
    tot = float(arr.sum()) + 1e-6
    ys, xs = np.indices(arr.shape)
    cy, cx = int(round(float((arr * ys).sum()) / tot)), int(round(float((arr * xs).sum()) / tot))
    out = np.zeros_like(arr)
    dy, dx = 24 - cy, 24 - cx
    y1s, y2s = max(0, -dy), min(48, 48 - dy)
    x1s, x2s = max(0, -dx), min(48, 48 - dx)
    out[y1s + dy:y2s + dy, x1s + dx:x2s + dx] = arr[y1s:y2s, x1s:x2s]
    return out

def _auto_compare_saved_crops():
    if len(_SAVED_CROPS) < 2:
        return
    lines = []
    for i in range(len(_SAVED_CROPS)):
        n1, _, im1 = _SAVED_CROPS[i]
        w1, h1 = im1.size
        ar1 = w1 / max(1.0, h1)
        A = _prep_center_ink(im1)
        for j in range(i + 1, len(_SAVED_CROPS)):
            n2, _, im2 = _SAVED_CROPS[j]
            w2, h2 = im2.size
            ar2 = w2 / max(1.0, h2)
            if max(ar1 / max(0.05, ar2), ar2 / max(0.05, ar1)) > 1.6 or max(h1 / max(1.0, h2), h2 / max(1.0, h1)) > 1.4:
                continue
            B = _prep_center_ink(im2)
            c_same = _best_shift_corr(A, B)
            c_vflip = _best_shift_corr(A, B[::-1, :])
            if max(c_same, c_vflip) >= 0.50 and abs(c_same - c_vflip) >= 0.015:
                verdict = "同向 (SAME)" if c_same > c_vflip else "上下反向 (OPPOSITE / V-FLIPPED)"
                lines.append(f"  - {n1} vs {n2}: corr_same={c_same:.3f}, corr_vflip={c_vflip:.3f} => 【{verdict}】(margin={abs(c_same-c_vflip):.3f})")
    if lines:
        print("\n[AUTO SYMBOL SYMMETRY CHECK (像素对称互相关自动校验)]")
        for ln in lines:
            print(ln)

atexit.register(_auto_compare_saved_crops)
'''


def detect_is_humanities(user_text: str, has_image: bool) -> bool:
    """Lightweight subject router: detect pure English/Politics/writing tasks to avoid noisy Python prompts."""
    if has_image or not user_text:
        return False
    stem_kw = ("计算", "求解", "方程", "积分", "微分", "矩阵", "概率", "方差", "应力", "扭矩", "传热", "精馏", "吸收", "解吸", "泵", "MPa", "kN", "kW", "mol", "代码", "python", "算法")
    hum_kw = ("完形填空", "阅读理解", "英译汉", "大作文", "小作文", "考研英语", "考研政治", "马原", "史纲", "毛中特", "新思想", "思修", "材料分析题", "Passage:", "Questions:")
    s_hits = sum(1 for k in stem_kw if k.lower() in user_text.lower())
    h_hits = sum(1 for k in hum_kw if k.lower() in user_text.lower())
    return h_hits > 0 and s_hits == 0


def retrieve_local_kb(user_text: str, max_cards: int = 2) -> str:
    """Millisecond keyword-matched local Markdown KB injection (latest politics terms / engineering notes)."""
    if not user_text or not LOCAL_KB_DIR or not os.path.isdir(LOCAL_KB_DIR):
        return ""
    matched = []
    try:
        for fn in sorted(os.listdir(LOCAL_KB_DIR)):
            if not fn.endswith(".md"):
                continue
            fpath = os.path.join(LOCAL_KB_DIR, fn)
            raw = open(fpath, "r", encoding="utf-8", errors="ignore").read()
            for block in re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE):
                if not block.startswith("##"):
                    continue
                lines = block.strip().splitlines()
                header = lines[0]
                m = re.search(r"关键词[：:]\s*(.+)", header)
                if not m:
                    continue
                kws = [k.strip() for k in re.split(r"[/、,，|]", m.group(1)) if k.strip()]
                hits = sum(1 for kw in kws if kw.lower() in user_text.lower())
                if hits > 0:
                    body = "\n".join(lines[1:]).strip()
                    if body:
                        matched.append((hits, f"[{fn}] {body}"))
        matched.sort(key=lambda x: x[0], reverse=True)
        if not matched:
            return ""
        cards = "\n".join(x[1] for x in matched[:max_cards])
        return f"\n\n【本地参考口径速查（自动命中）】\n{cards}"
    except Exception:
        return ""

VERIFY_FOLLOWUP_TMPL = (
    "本地 Python 刚刚自动运行了你附带的验算代码，实际输出如下：\n"
    "```text\n{py_out}\n```\n"
    "请快速核对以上 Python 实跑输出与你的手算数值、公式量纲以及题干给出的全部已知条件（检查是否有漏用的已知参数或单位换算疏漏）：\n"
    "- 复核数值残差时，请打印实际残差和容差。超出容差时明确报告 MISMATCH。\n"
    "- 若完全一致且无量纲/漏参/方向矛盾，请**严禁重写代码或复述推导过程**，仅用 ≤120 字简短回复「【验算一致，维持原答案】」并一行复述关键最终数值即可立即结束；\n"
    "- 若发现数值偏差、量纲不闭合、漏用已知条件，**或原文字中的定性方向/增减趋势（如增大/减小、上升/下降、向左/向右）与 Python 实跑输出的数值正负号或扫描表格趋势相矛盾**，请立刻以 Python 实算结果为准修正并给出更新后的【最终答案】；\n"
    "- 若上方 Python 代码报错（`exit_code!=0`），请直接快速核对关键方程/特征多项式/积分半轴并指出正确结果，切勿在思考中冗长空转，确保给出清晰的修正版【最终答案】。"
)


def make_plan_app_three_views(url: str) -> tuple[str, str, str] | None:
    """Build 3 physically enhanced views (crisp, ink-boldened gamma+minfilter, ultra-sharp) for Plan A++."""
    if not HAS_PIL or not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        return None
    try:
        import numpy as np
        from scipy.ndimage import minimum_filter
        _, b64_data = url.split(";base64,", 1)
        raw = Image.open(io.BytesIO(base64.b64decode(b64_data)))
        if raw.mode != "RGB":
            bg = Image.new("RGB", raw.size, (255, 255, 255))
            if raw.mode == "RGBA":
                bg.paste(raw, mask=raw.split()[3])
                raw = bg
            else:
                raw = raw.convert("RGB")
        w, h = raw.size
        scale = min(2.0, max(1.0, 1800.0 / max(1, max(w, h))))
        up = raw.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS) if scale > 1.05 else raw.copy()

        v1 = ImageOps.autocontrast(up, cutoff=0.5).filter(ImageFilter.UnsharpMask(radius=1.2, percent=140, threshold=2))

        v2_base = ImageOps.autocontrast(up, cutoff=1.0)
        arr = np.asarray(v2_base, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), 1.9) * 255.0
        arr = minimum_filter(arr, size=(3, 3, 1))
        v2 = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))

        v3 = ImageOps.autocontrast(up, cutoff=1.5).filter(ImageFilter.UnsharpMask(radius=1.6, percent=190, threshold=1))
        return _pil_to_png_data_url(v1), _pil_to_png_data_url(v2), _pil_to_png_data_url(v3)
    except Exception as e:
        sys.stderr.write(f"[PlanA++] 3-view generation fallback: {e}\n")
        sys.stderr.flush()
        return None


def run_plan_app_stage0(raw_url: str, model_name: str) -> tuple[str, str] | None:
    """Run Plan A++ Stage 0: 3 independent vision-only readouts, returning (bold_ink_url, consensus_block)."""
    views = make_plan_app_three_views(raw_url)
    if not views:
        return None
    v1_url, v2_url, v3_url = views
    specs = [
        ("视角1·标准锐化", v1_url, PLAN_APP_PROMPT_STD, 0.15, 42),
        ("视角2·墨迹压黑加粗", v2_url, PLAN_APP_PROMPT_STD, 0.15, 101),
        ("视角3·强对比反偏置复核", v3_url, PLAN_APP_PROMPT_ANTIBIAS, 0.45, 202),
    ]
    readouts = []
    t0 = time.time()
    for label, v_url, v_prompt, temp, seed in specs:
        payload = {
            "model": model_name,
            "stream": False,
            "temperature": temp,
            "top_p": 0.90,
            "seed": seed,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": v_url}},
                {"type": "text", "text": v_prompt},
            ]}],
        }
        try:
            req = urllib.request.Request(
                f"{UPSTREAM_BASE}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", errors="replace"))
            txt = (d["choices"][0]["message"].get("content") or "").strip()[:1400]
            readouts.append((label, txt))
        except Exception as e:
            sys.stderr.write(f"[PlanA++] Stage0 {label} skipped: {e}\n")
            sys.stderr.flush()
    if not readouts:
        return None
    sys.stderr.write(f"[PlanA++] Stage 0 completed {len(readouts)}/3 views in {time.time()-t0:.1f}s\n")
    sys.stderr.flush()
    blocks = [f"---【读图员 · {lbl}】---\n{txt}" for lbl, txt in readouts]
    consensus_text = (
        "\n\n【Plan A++ 三视角独立读图共识报告（已附加墨迹复原图，仅供仲裁与防错）】\n"
        + "\n\n".join(blocks)
        + "\n\n【仲裁纪律】：凡三份读图记录一致的数值、文字与箭头方向直接采信、绝不遗漏；"
          "凡存在分歧的箭头指向或斜截面角度，请亲自重点核对墨迹加粗图中的该处像素并以多数一致且最清晰的画法裁决。"
    )
    return v2_url, consensus_text


def _pil_to_png_data_url(img: "Image.Image") -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def enhance_and_zoom_data_url_image(url: str, allow_multi_crop: bool = True) -> tuple[str, list[tuple[str, str]]]:
    """Crispness-enhance engineering diagrams and optionally produce 2 overlapping zoomed detail crops."""
    if not ENHANCE_IMAGES or not HAS_PIL or not isinstance(url, str):
        return url, []
    if not url.startswith("data:image/") or ";base64," not in url:
        return url, []
    t0 = time.time()
    try:
        _, b64_data = url.split(";base64,", 1)
        raw = base64.b64decode(b64_data)
        img = Image.open(io.BytesIO(raw))
        orig_size = img.size
        if img.mode not in ("RGB", "L"):
            # Composite alpha onto white background so thin dark lines stay high-contrast
            bg = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == "RGBA":
                bg.paste(img, mask=img.split()[3])
                img = bg
            else:
                img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")

        w, h = img.size
        long_side = max(w, h)
        if long_side < 1600:
            scale = min(2.0, 1600.0 / max(1, long_side))
            nw, nh = int(round(w * scale)), int(round(h * scale))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)

        img = ImageOps.autocontrast(img, cutoff=0.5)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
        full_url = _pil_to_png_data_url(img)

        zoom_crops: list[tuple[str, str]] = []
        if allow_multi_crop and MULTI_CROP_IMAGES:
            # Locate non-white ink bounding box to focus zoom on actual diagram content
            gray = img.convert("L")
            inv = ImageOps.invert(gray)
            mask = inv.point(lambda p: 255 if p > 22 else 0)
            bbox = mask.getbbox()
            if bbox:
                x0, y0, x1, y1 = bbox
                pad_x = max(12, int((x1 - x0) * 0.03))
                pad_y = max(12, int((y1 - y0) * 0.03))
                x0 = max(0, x0 - pad_x)
                y0 = max(0, y0 - pad_y)
                x1 = min(img.size[0], x1 + pad_x)
                y1 = min(img.size[1], y1 + pad_y)
                bw, bh = x1 - x0, y1 - y0
                if bw >= 240 and bh >= 160:
                    aspect = bw / max(1.0, float(bh))
                    if aspect >= 1.25:
                        # Wide diagram (shaft/beam/piping): 55% left & 55% right overlapping zoomed crops
                        mid_r = x0 + int(bw * 0.55)
                        mid_l = x0 + int(bw * 0.45)
                        boxes = [("左半区高倍细节放大图", (x0, y0, mid_r, y1)), ("右半区高倍细节放大图", (mid_l, y0, x1, y1))]
                    else:
                        # Tall/square diagram (column/multi-line exam): 55% top & 55% bottom overlapping zoomed crops
                        mid_b = y0 + int(bh * 0.55)
                        mid_t = y0 + int(bh * 0.45)
                        boxes = [("上半区高倍细节放大图", (x0, y0, x1, mid_b)), ("下半区高倍细节放大图", (x0, mid_t, x1, y1))]
                    for label, box in boxes:
                        crop = img.crop(box)
                        cw, ch = crop.size
                        # Cap crop long side at 960px so vision token overhead stays light while preserving sharp arrows
                        if max(cw, ch) > 960:
                            s = 960.0 / max(cw, ch)
                            crop = crop.resize((int(round(cw * s)), int(round(ch * s))), Image.Resampling.LANCZOS)
                        zoom_crops.append((label, _pil_to_png_data_url(crop)))

        ms = (time.time() - t0) * 1000.0
        sys.stderr.write(
            f"[PlanA-Proxy] Enhanced diagram {orig_size[0]}x{orig_size[1]} -> {img.size[0]}x{img.size[1]} "
            f"(+{len(zoom_crops)} zoom crops) in {ms:.1f}ms\n"
        )
        sys.stderr.flush()
        return full_url, zoom_crops
    except Exception as e:
        sys.stderr.write(f"[PlanA-Proxy] Image enhance skipped: {e}\n")
        sys.stderr.flush()
        return url, []


def extract_python_block(text: str) -> str:
    matches = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return ""
    if len(matches) > 1 and any("save_crop(" in m for m in matches):
        return "\n\n".join(m.strip() for m in matches if m.strip())
    return matches[-1].strip()


_PY_COMPAT_PRELUDE = (
    "import math, json, time\n"
    "try:\n"
    "    import numpy as np\n"
    "    if not hasattr(np, 'trapz') and hasattr(np, 'trapezoid'):\n"
    "        np.trapz = np.trapezoid\n"
    "except Exception:\n"
    "    pass\n"
)


def _sanitize_py_code(code: str) -> str:
    # Normalize Unicode minus signs emitted in Python expressions.
    return code.replace("\u2212", "-").replace("\u2013", "-")


def _python_prelude(prelude: str) -> str:
    if not PY_MEMORY_MIB:
        return prelude
    limit = PY_MEMORY_MIB * 1024**2
    return f"import resource\nresource.setrlimit(resource.RLIMIT_AS, ({limit}, {limit}))\n" + prelude


def _run_python_child(*args: str, cwd: str, extra_env: dict | None = None):
    cmd = [sys.executable]
    if PY_ISOLATED:
        cmd.extend(["-I", "-X", "utf8"])
        # Numerical wheels can need system DLL/library search paths.
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "TMPDIR",
        }}
    else:
        env = os.environ.copy()
        env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if PY_NO_NETWORK:
        cmd = ["unshare", "--user", "--map-root-user", "--net", "--", *cmd]
    env.update(extra_env or {})
    return subprocess.run(
        [*cmd, *args], cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=PY_TIMEOUT,
    )


def exec_run_python(code: str) -> tuple[int, str, float]:
    if not PY_EXEC:
        return -1, "Python execution disabled (QWEN4_PY_EXEC=0)", 0.0
    t0 = time.time()
    try:
        wrapped = _python_prelude(_PY_COMPAT_PRELUDE) + _sanitize_py_code(code)
        with tempfile.TemporaryDirectory(prefix="qwen4_python_") as tmp:
            res = _run_python_child("-c", wrapped, cwd=tmp)
        ms = round((time.time() - t0) * 1000.0, 1)
        out = res.stdout.strip()
        err = res.stderr.strip()
        parts = []
        if out:
            parts.append(out)
        if err:
            parts.append(f"[stderr]\n{err}")
        if ms >= 1500.0:
            parts.append(f"[perf_timing] sandbox_wall_ms={ms:.1f}ms")
        if not parts:
            parts.append("(no output)")
        return res.returncode, "\n".join(parts)[:3000], ms
    except subprocess.TimeoutExpired:
        ms = round((time.time() - t0) * 1000.0, 1)
        return -1, f"ERROR: Python execution timed out ({PY_TIMEOUT}s)", ms
    except Exception as e:
        ms = round((time.time() - t0) * 1000.0, 1)
        return -1, f"ERROR: {e}", ms


def pre_analyze_diagram_cv(raw: Image.Image) -> str:
    """
    0.04s deterministic CPU visual pre-locator (100% general, zero extra images):
    1. Detects multi-problem tall scan pages & horizontal whitespace bands;
    2. Locates primary sparse engineering-figure y-band vs dense text lines;
    3. Detects strong horizontal shaft/beam axis bands so save_crop hits dead-center on Turn 1.
    """
    try:
        import numpy as np
        g = np.asarray(raw.convert("L"), dtype=np.float32)
        h, w = g.shape
        if h < 80 or w < 80:
            return ""
        ink = (g < 200).astype(np.float32)
        row_density = ink.mean(axis=1)
        notes = []

        # 1. Multi-problem tall scan page detection
        if h / max(1.0, w) > 1.25:
            # Find major blank horizontal dividers (row_density < 0.002 for >= 2.5% of page height)
            blank = row_density < 0.002
            min_gap = max(12, int(h * 0.025))
            splits = []
            run_s = None
            for i, is_b in enumerate(blank):
                if is_b and run_s is None:
                    run_s = i
                elif not is_b and run_s is not None:
                    if i - run_s >= min_gap:
                        splits.append((run_s + i) // 2)
                    run_s = None
            if len(splits) >= 2:
                bounds = [0] + splits + [h]
                segs = [f"[{int(bounds[i]*1000/h)}-{int(bounds[i+1]*1000/h)}]" for i in range(len(bounds)-1) if bounds[i+1]-bounds[i] > h*0.08]
                if len(segs) >= 2:
                    notes.append(f"疑似多题同页扫描件，纵向区块 y≈{', '.join(segs[:5])}（请严格只解目标题，忽略他题）")

        # 2. Detect strong long horizontal shaft/beam lines (continuous ink span >= 22% of width)
        strong_rows = np.where(row_density > 0.22)[0]
        if len(strong_rows) >= 2:
            # Group contiguous rows into horizontal line bands
            bands = []
            s = strong_rows[0]
            prev = strong_rows[0]
            for r in strong_rows[1:]:
                if r <= prev + 4:
                    prev = r
                else:
                    bands.append((s, prev))
                    s = prev = r
            bands.append((s, prev))
            # Find prominent paired/main horizontal shaft band (e.g. two lines within 25% of height)
            shaft_cands = []
            for y1, y2 in bands:
                xs = np.where(ink[y1:y2+1, :].max(axis=0) > 0)[0]
                if len(xs) > 0 and (xs[-1] - xs[0]) > w * 0.22:
                    shaft_cands.append((int(xs[0]*1000/w), int(y1*1000/h), int(xs[-1]*1000/w), int(y2*1000/h)))
            if shaft_cands:
                x_min = min(c[0] for c in shaft_cands)
                x_max = max(c[2] for c in shaft_cands)
                y_min = max(0, min(c[1] for c in shaft_cands) - 60)
                y_max = min(1000, max(c[3] for c in shaft_cands) + 60)
                notes.append(f"检测到主水平杆件/轴线/基线区约 [{x_min},{y_min}-{x_max},{y_max}]（若需 save_crop 核对细箭头/尺寸请优先对准此区域）")

        if not notes:
            return ""
        return "【本地视觉坐标预定位（0-1000 标尺参考）】" + "；".join(notes) + "。"
    except Exception:
        return ""


def add_margin_ruler_data_url(data_url: str) -> tuple[str, bytes | None, str]:
    """Decode original data_url, trim whitespace, run 0.04s CV pre-locator, preserve raw PNG bytes, and attach 0-1000 ruler."""
    if not HAS_PIL or not data_url.startswith("data:image/"):
        return data_url, None, ""
    try:
        header, b64 = data_url.split(",", 1)
        raw_bytes = base64.b64decode(b64)
        raw = Image.open(io.BytesIO(raw_bytes))
        if raw.mode != "RGB":
            bg = Image.new("RGB", raw.size, (255, 255, 255))
            if raw.mode == "RGBA":
                bg.paste(raw, mask=raw.split()[3])
                raw = bg
            else:
                raw = raw.convert("RGB")
        # P0: Auto-trim empty outer white margins (>243 brightness) to boost effective ViT resolution for free!
        try:
            gray_inv = ImageOps.invert(raw.convert("L")).point(lambda p: 255 if p > 12 else 0)
            bbox = gray_inv.getbbox()
            if bbox:
                bx1, by1, bx2, by2 = bbox
                pad_m = 12
                bx1, by1 = max(0, bx1 - pad_m), max(0, by1 - pad_m)
                bx2, by2 = min(raw.size[0], bx2 + pad_m), min(raw.size[1], by2 + pad_m)
                if (bx2 - bx1) >= 80 and (by2 - by1) >= 80:
                    if (bx2 - bx1) * (by2 - by1) < raw.size[0] * raw.size[1] * 0.90:
                        raw = raw.crop((bx1, by1, bx2, by2))
        except Exception:
            pass
        cv_hint = pre_analyze_diagram_cv(raw)
        # Save uncompressed original RGB bytes for crisp save_crop
        orig_buf = io.BytesIO()
        raw.save(orig_buf, format="PNG", optimize=False)
        clean_orig_bytes = orig_buf.getvalue()

        w, h = raw.size
        disp = raw
        if max(w, h) < 1600:
            s = min(1.8, 1600.0 / max(1, max(w, h)))
            disp = raw.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
            w, h = disp.size
        disp = ImageOps.autocontrast(disp, cutoff=0.5).filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))

        pad = 44
        canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (255, 255, 255))
        canvas.paste(disp, (pad, pad))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([pad - 1, pad - 1, pad + w, pad + h], outline=(180, 40, 40), width=1)
        for t in range(0, 1001, 100):
            x = pad + int(round(w * t / 1000.0))
            y = pad + int(round(h * t / 1000.0))
            draw.line([(x, pad - 10), (x, pad)], fill=(190, 30, 30), width=2)
            draw.line([(x, pad + h), (x, pad + h + 10)], fill=(190, 30, 30), width=2)
            draw.text((max(2, x - 12), 6), str(t), fill=(180, 20, 20))
            draw.text((max(2, x - 12), pad + h + 14), str(t), fill=(180, 20, 20))
            draw.line([(pad - 10, y), (pad, y)], fill=(30, 70, 190), width=2)
            draw.line([(pad + w, y), (pad + w + 10, y)], fill=(30, 70, 190), width=2)
            draw.text((4, max(2, y - 6)), str(t), fill=(20, 60, 180))
            draw.text((pad + w + 12, max(2, y - 6)), str(t), fill=(20, 60, 180))
        return _pil_to_png_data_url(canvas), clean_orig_bytes, cv_hint
    except Exception:
        return data_url, None, ""


def exec_run_omega_python(code: str, raw_img_bytes: bytes | None) -> tuple[int, str, float, list[tuple[str, str]]]:
    """Run Plan Ω Visual Code Interpreter sandbox; returns (rc, stdout, ms, [(crop_name, data_url), ...])."""
    if not raw_img_bytes or not PY_EXEC:
        rc, out, ms = exec_run_python(code)
        return rc, out, ms, []
    with tempfile.TemporaryDirectory(prefix="omega_proxy_") as tmp:
        img_path = os.path.join(tmp, "orig.png")
        crop_dir = os.path.join(tmp, "crops")
        os.makedirs(crop_dir, exist_ok=True)
        with open(img_path, "wb") as f:
            f.write(raw_img_bytes)
        script_path = os.path.join(tmp, "run.py")
        prelude = _python_prelude(OMEGA_SANDBOX_PRELUDE)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(prelude + "\n# --- MODEL CODE ---\n" + _sanitize_py_code(code) + "\n")
        env = {"OMEGA_IMG_PATH": img_path, "OMEGA_CROP_DIR": crop_dir}
        t0 = time.time()
        try:
            res = _run_python_child(script_path, cwd=tmp, extra_env=env)
            ms = round((time.time() - t0) * 1000.0, 1)
            parts = []
            if res.stdout.strip():
                parts.append(res.stdout.strip())
            if res.stderr.strip():
                parts.append(f"[stderr]\n{res.stderr.strip()}")
            out = "\n".join(parts)[:3000] if parts else "(no output)"
            rc = res.returncode
        except subprocess.TimeoutExpired:
            ms, out, rc = round((time.time() - t0) * 1000.0, 1), f"ERROR: Python execution timed out ({PY_TIMEOUT}s)", -1
        except Exception as e:
            ms, out, rc = round((time.time() - t0) * 1000.0, 1), f"ERROR: {e}", -1

        # Self-healing fallback: if a stray typo caused SyntaxError in a save_crop() script, salvage all valid save_crop(...) calls!
        if rc != 0 and "SyntaxError" in out and "save_crop(" in code:
            salvaged = re.findall(r'save_crop\(\s*["\'][^"\']+["\']\s*(?:,\s*[^,\)\n]+){4,5}\)', code)
            if salvaged:
                heal_path = os.path.join(tmp, "heal.py")
                with open(heal_path, "w", encoding="utf-8") as hf:
                    hf.write(prelude + "\n# --- SALVAGED CROPS ---\n" + "\n".join(salvaged) + "\n")
                try:
                    res_h = _run_python_child(heal_path, cwd=tmp, extra_env=env)
                    if res_h.returncode == 0 and res_h.stdout.strip():
                        rc = 0
                        out = "[AUTO-HEALED save_crop syntax typo]\n" + res_h.stdout.strip()[:2800]
                except Exception:
                    pass

        crops = []
        for fn in sorted(os.listdir(crop_dir))[:4]:
            fp = Path(crop_dir) / fn
            if fp.is_symlink() or not fp.is_file() or fp.suffix != ".png":
                continue
            try:
                with open(fp, "rb") as cf:
                    b64 = base64.b64encode(cf.read()).decode("ascii")
                crops.append((fn, f"data:image/png;base64,{b64}"))
            except Exception:
                pass
        return rc, out, ms, crops


def prepare_upstream_payload(raw_payload: dict) -> tuple[dict, bool, bytes | None]:
    """Strip OpenAI tools protocol and inject Plan-A / Plan-Ω hint cleanly."""
    payload = dict(raw_payload)
    # 1. Strip tool calling completely so Qwen4 stays in native chat distribution
    payload.pop("tools", None)
    payload.pop("tool_choice", None)
    payload.pop("parallel_tool_calls", None)
    payload.pop("reasoning_budget", None)
    payload.pop("_qwen4_deep", None)
    if payload.get("reasoning_effort") not in ("low", "high"):
        payload.pop("reasoning_effort", None)

    # 2. Clean any historical tool messages and enhance embedded diagrams
    orig_msgs = payload.get("messages") or []
    cleaned_msgs = []
    has_image = False
    omega_raw_bytes: bytes | None = None
    for m in orig_msgs:
        role = m.get("role")
        if role == "tool":
            txt = m.get("content") or ""
            if txt:
                cleaned_msgs.append({"role": "user", "content": f"[工具输出]\n{txt}"})
            continue
        nm = dict(m)
        nm.pop("tool_calls", None)
        nm.pop("tool_call_id", None)
        if role == "assistant" and not nm.get("content"):
            continue
        content = nm.get("content")
        if isinstance(content, list):
            img_count = sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
            allow_zoom = (img_count == 1)
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    has_image = True
                    img_obj = part.get("image_url")
                    if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                        new_part = dict(part)
                        new_img = dict(img_obj)
                        if PLAN_OMEGA_VISION and allow_zoom:
                            ruler_url, raw_b, cv_hint = add_margin_ruler_data_url(img_obj["url"])
                            new_img["url"] = ruler_url
                            new_part["image_url"] = new_img
                            new_parts.append(new_part)
                            if cv_hint:
                                new_parts.append({"type": "text", "text": cv_hint})
                            if raw_b:
                                omega_raw_bytes = raw_b
                            continue
                        full_url, zoom_crops = enhance_and_zoom_data_url_image(img_obj["url"], allow_multi_crop=allow_zoom)
                        new_img["url"] = full_url
                        new_part["image_url"] = new_img
                        new_parts.append(new_part)
                        if zoom_crops:
                            new_parts.append({
                                "type": "text",
                                "text": "【系统自动附加局部高倍放大图（仅供核对细小箭头方向、正反转向与尺寸数字，切勿当作两道不同的题）】",
                            })
                            for z_lbl, z_url in zoom_crops:
                                new_parts.append({"type": "text", "text": f"（{z_lbl}）"})
                                new_parts.append({"type": "image_url", "image_url": {"url": z_url}})
                        continue
                new_parts.append(dict(part) if isinstance(part, dict) else part)
            nm["content"] = new_parts
        cleaned_msgs.append(nm)

    # 2b. Optional Plan A++ Stage-0 3-View Visual Consensus on the latest user image
    if PLAN_APP_VISION and has_image and cleaned_msgs:
        for m in reversed(cleaned_msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                img_indices = [idx for idx, p in enumerate(m["content"]) if isinstance(p, dict) and p.get("type") == "image_url"]
                if len(img_indices) == 1:
                    img_obj = m["content"][img_indices[0]].get("image_url")
                    if not isinstance(img_obj, dict) or not isinstance(img_obj.get("url"), str):
                        break
                    cur_url = img_obj["url"]
                    res_app = run_plan_app_stage0(cur_url, payload.get("model", "qwen4-35b-a3b-stem"))
                    if res_app:
                        bold_url, consensus_txt = res_app
                        m["content"][img_indices[0]]["image_url"]["url"] = bold_url
                        m["content"].append({"type": "text", "text": consensus_txt})
                break

    # 3. Inject subject-adaptive Plan-A hint + local KB cards (idempotent)
    last_user_text = ""
    for m in reversed(cleaned_msgs):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                last_user_text = c
            elif isinstance(c, list):
                last_user_text = "\n".join(p["text"] for p in c if isinstance(p, dict) and p.get("type") == "text"
                                           and isinstance(p.get("text"), str))
            break

    is_deep_mode = bool(_DEEP_COMMAND.search(last_user_text))
    if is_deep_mode:
        # Strip /deep trigger token from user messages cleanly
        for m in cleaned_msgs:
            if m.get("role") == "user":
                if isinstance(m.get("content"), str):
                    m["content"] = _DEEP_COMMAND.sub("", m["content"]).strip()
                elif isinstance(m.get("content"), list):
                    for p in m["content"]:
                        if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                            p["text"] = _DEEP_COMMAND.sub("", p["text"]).strip()

    pitfall_lines = []
    if any(k in last_user_text for k in ("切槽", "拉压", "截面", "材料力学", "扭转")):
        pitfall_lines.append("• [避坑核查] 务必结合坐标标尺核对切槽是单边还是双边、净截面尺寸及位移正负方向（以固定端指向自由端为参考）。")
    if any(k in last_user_text for k in ("管路", "离心泵", "阀门", "柏努利", "化工原理")):
        pitfall_lines.append("• [避坑核查] 务必先锁定 k1/k2 各自对应高位槽还是低位槽，并明确总长度 L 是否含出口局部阻力当量长度。")
    if any(k in last_user_text.lower() for k in ("conv", "卷积", "ms", "性能", "加速", "vectoriz", "numpy")):
        pitfall_lines.append("• [避坑核查] 性能题严禁 Python 嵌套循环，优先 NumPy 向量化/sliding_window_view/FFT，最终代码块保持干净实现无多余顶层测试脚本。")
    if is_deep_mode:
        pitfall_lines.append("• [/deep 重炮模式] 请同时用两种独立方法（解析推导 + 独立 Python 数值/枚举对拍）交叉验证，若不一致立即自纠！")
    pitfall_hint = ("\n" + "\n".join(pitfall_lines) + "\n") if pitfall_lines else ""

    is_hum = detect_is_humanities(last_user_text, has_image)
    kb_hint = retrieve_local_kb(last_user_text) + pitfall_hint
    if is_hum:
        extra_hint = PLAN_A_HUMANITIES_HINT + kb_hint
    elif PLAN_OMEGA_VISION and has_image and omega_raw_bytes:
        extra_hint = PLAN_OMEGA_VISION_HINT + kb_hint
    else:
        extra_hint = PLAN_A_SYSTEM_HINT + (PLAN_A_VISION_HINT if has_image else "") + kb_hint

    already_hinted = any(
        m.get("role") == "system" and isinstance(m.get("content"), str) and (
            "本地自动 Python 验算规则" in m["content"]
            or "考研文科/英语/政治考场规范" in m["content"]
            or "Plan Ω 视觉代码解释器" in m["content"]
        )
        for m in cleaned_msgs
    )
    if not already_hinted:
        sys_idx = next((i for i, m in enumerate(cleaned_msgs) if m.get("role") == "system"), None)
        if sys_idx is not None and isinstance(cleaned_msgs[sys_idx].get("content"), str):
            cleaned_msgs[sys_idx] = dict(cleaned_msgs[sys_idx])
            cleaned_msgs[sys_idx]["content"] = cleaned_msgs[sys_idx]["content"] + extra_hint
        else:
            cleaned_msgs.insert(
                0,
                {
                    "role": "system",
                    "content": "你是一位严谨高效的专家助手。" + extra_hint,
                },
            )

    payload["messages"] = cleaned_msgs
    if is_deep_mode:
        payload["_qwen4_deep"] = True
    return payload, PY_EXEC, omega_raw_bytes


def make_chunk(cid: str, created: int, model: str, delta: dict, finish_reason=None, usage=None) -> bytes:
    obj = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        obj["usage"] = usage
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")


def merge_usage(u1: dict | None, u2: dict | None) -> dict | None:
    if not u1 and not u2:
        return None
    u1 = u1 or {}
    u2 = u2 or {}
    return {
        "prompt_tokens": int(u1.get("prompt_tokens", 0)) + int(u2.get("prompt_tokens", 0)),
        "completion_tokens": int(u1.get("completion_tokens", 0)) + int(u2.get("completion_tokens", 0)),
        "total_tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
    }


def build_turn2_payload(t1_payload: dict, t1_content: str, rc: int, py_out: str, crops: list[tuple[str, str]] | None = None) -> dict:
    t2 = dict(t1_payload)
    t2.pop("_qwen4_deep", None)
    t2_msgs = list(t1_payload["messages"])
    t2_msgs.append({"role": "assistant", "content": t1_content})
    if crops:
        parts = [
            {"type": "text", "text": f"本地视觉代码解释器已执行完毕（exit_code={rc}），输出如下：\n```text\n{py_out}\n```"},
            {"type": "text", "text": (
                f"\n以下为你刚裁出的 **{len(crops)} 张 6× 原像素高清放大图**。"
                "请结合上方 `[AUTO SYMBOL SYMMETRY CHECK]` 像素对称互相关自动校验结论与 6× 放大图逐张核对每个箭头尖端实际指向、角度标注、标高及截面接触宽度。"
                "**严禁无视 `[AUTO SYMBOL SYMMETRY CHECK]` 中明确给出的【上下反向 (OPPOSITE)】像素铁证而强行假设全部同向！**"
                "请据此修正任何读图误判，给出完整推导、明确【最终答案】，并附一段**独立双路径物理守恒 Python/SymPy 验算代码**！"
            )},
        ]
        for _, curl in crops:
            parts.append({"type": "image_url", "image_url": {"url": curl}})
        t2_msgs.append({"role": "user", "content": parts})
        t2["messages"] = t2_msgs
        t2["max_tokens"] = 12288  # Room for the full visual reasoning pass and answer.
        return t2

    # Pure-text verification turn: strip heavy image payloads so low-effort verification never wastes 30s re-prefilling images!
    text_only_msgs = []
    for m in t2_msgs:
        mc = m.get("content")
        if isinstance(mc, list):
            txt_parts = [p["text"] for p in mc if isinstance(p, dict) and p.get("type") == "text"
                         and isinstance(p.get("text"), str)]
            text_only_msgs.append({"role": m.get("role", "user"), "content": "\n".join(x for x in txt_parts if x).strip() or "(图示已核对)"})
        else:
            text_only_msgs.append(m)
    text_only_msgs.append(
        {
            "role": "user",
            "content": VERIFY_FOLLOWUP_TMPL.format(py_out=f"exit_code={rc}\n{py_out}"),
        }
    )
    t2["messages"] = text_only_msgs
    t2["reasoning_effort"] = "low"
    t2["max_tokens"] = 1536 if rc == 0 else 3072
    return t2


# ==================== Route 7.1: On-Demand Red-Blue-Judge Adversarial Protocol ====================
RED_TEAM_MODE = os.environ.get("QWEN4_RED_TEAM", "auto").strip().lower()
_RED_TRIGGER_RE = re.compile(r"\b(?:FAIL|MISMATCH|WRONG_ANSWER|AssertionError)\b")


def needs_red_team_escalation(rc: int, py_out: str, force_deep: bool = False) -> bool:
    """Zero-overhead on passing problems; escalates to independent Red-Blue-Judge only on logic/oracle failure, /deep, or 'always'."""
    if force_deep:
        return True
    if RED_TEAM_MODE == "off":
        return False
    if RED_TEAM_MODE == "always":
        return True
    # Only escalate on true verification/assertion failures (not minor syntax/typo rc=1 in quick scripts)
    return bool(_RED_TRIGGER_RE.search(py_out or ""))


def _extract_orig_user_text(t1_payload: dict) -> str:
    parts = []
    for m in t1_payload.get("messages") or []:
        if m.get("role") != "user":
            continue
        mc = m.get("content")
        if isinstance(mc, list):
            for p in mc:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    parts.append(p["text"])
        elif isinstance(mc, str) and mc:
            parts.append(mc)
    return "\n".join(parts).strip() or "(请参考原题)"


def _call_upstream_sync(payload: dict, timeout: int = 480) -> tuple[str, dict | None]:
    req = urllib.request.Request(
        f"{UPSTREAM_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", errors="replace"))
    return d["choices"][0]["message"].get("content") or "", d.get("usage")


def run_red_team_adversarial(t1_payload: dict, blue_content: str, rc: int, py_out: str) -> tuple[str, dict | None]:
    """
    Independent stateless Red-Teamer -> Local Sandbox Judge -> Blue Repair.
    Breaks single-session Path Fixation (e.g., wrong algorithm invariant / off-by-one boundary / formula bug).
    """
    orig_q = _extract_orig_user_text(t1_payload)
    base_model = t1_payload.get("model", "qwen4-35b-a3b-stem")

    red_sys = (
        "你是极其严苛的独立红军挑刺官（Red-Teamer）。你没有历史包袱，必须假设蓝军的初版解答存在隐蔽致命错误！\n"
        "请从以下维度无情攻击并推翻蓝军的错误假设：\n"
        "1) 算法不变量与下标混淆（如排序会打乱原始下标、边界端点 ±1 遗漏、数据结构越界）；\n"
        "2) 概率/随机过程/物理公式推导漏洞（对随机过程务必写千步状态演化暴力对拍，对数学计数务必写小规模暴力枚举对拍）；\n"
        "3) 代码题必须写小规模随机暴力对拍脚本直接复现并定位蓝军反例；\n"
        "4) 严格核查题干要求的输出格式与单位量纲。\n"
        "请给出简明攻击诊断，并务必输出一个完整的 ```python ... ``` 独立反例/精确对拍验证脚本！"
    )
    red_user = (
        f"【原题】\n{orig_q[:5000]}\n\n"
        f"【蓝军初版解答】\n{blue_content[:5500]}\n\n"
        f"【初版沙箱输出 (exit_code={rc})】\n```text\n{(py_out or '')[:1800]}\n```\n\n"
        "请彻底跳出蓝军固有思路，找出根本错误并写出独立 Python 反例/精确验算脚本！"
    )
    red_pld = {
        "model": base_model,
        "stream": False,
        "temperature": 0.35,
        "top_p": 0.92,
        "reasoning_effort": "high",
        "max_tokens": 2560,
        "messages": [
            {"role": "system", "content": red_sys},
            {"role": "user", "content": red_user},
        ],
    }
    try:
        red_reply, u_red = _call_upstream_sync(red_pld, timeout=240)
    except Exception as e:
        return f"（红蓝对抗红军阶段异常：{e}）", None

    red_code = extract_python_block(red_reply)
    sbx_red_txt = "(红军未提供可执行脚本)"
    ms_red = 0.0
    rc_red = -1
    if red_code:
        rc_red, out_red, ms_red = exec_run_python(red_code)
        sbx_red_txt = f"exit_code={rc_red} (耗时 {ms_red:.1f} ms)\n{out_red}"

    blue_sys = (
        "你是顶级算法与理工科专家（蓝军重构模式）。独立红军刚刚对你的初版解答进行了无情审计并在铁面沙箱执行了反例/精确对拍脚本。\n"
        "请彻底抛弃被证伪的旧假设，严格依据沙箱客观实测结果重构正确解法：\n"
        "- 若是代码/性能题：务必输出一个完整、干净、无顶层测试 print/assert 污染的最终 ```python ... ``` 实现；\n"
        "- 若是数学/工程/视觉题：给出修正后的清晰推导与明确【最终答案】（若题干要求特定 JSON/分数格式请严格遵守）。"
    )
    blue_user = (
        f"【原题】\n{orig_q[:5000]}\n\n"
        f"【独立红军攻击报告】\n{red_reply[:4000]}\n\n"
        f"【铁面沙箱实测客观结果】\n```text\n{sbx_red_txt[:2200]}\n```\n\n"
        "请据此彻底修复所有缺陷，输出最终严谨解答与【最终答案】！"
    )
    blue_pld = {
        "model": base_model,
        "stream": False,
        "temperature": 0.20,
        "top_p": 0.90,
        "reasoning_effort": "high",
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": blue_sys},
            {"role": "user", "content": blue_user},
        ],
    }
    try:
        blue_repaired, u_blue = _call_upstream_sync(blue_pld, timeout=300)
    except Exception as e:
        return f"（红蓝对抗蓝军重构阶段异常：{e}）", u_red

    merged_u = merge_usage(u_red, u_blue)
    report = (
        f"> **🛡️ Plan Ω × 路线 7.1 红蓝军三角对抗**\n"
        f"> 铁面沙箱红军对拍：`exit_code={rc_red}`，耗时 `{ms_red:.1f} ms`\n"
        f"```text\n{sbx_red_txt[:1200]}\n```\n\n"
        f"**⚔️ 蓝军对抗重构最终解答：**\n\n{blue_repaired}"
    )
    return report, merged_u


_LAST_LORA_SCALE: float | None = None
_LORA_SCALE_LOCK = threading.Lock()
_LORA_REQUEST_LOCK = threading.Lock()


def _req_has_image(req_json: dict) -> bool:
    for m in req_json.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                    return True
    return False


def _lora_auto_enabled() -> bool:
    return os.environ.get("QWEN4_LORA_AUTO", "1").strip().lower() not in ("0", "false", "off", "no")


def _sync_dynamic_lora_scale(has_image: bool) -> None:
    global _LAST_LORA_SCALE
    if not _lora_auto_enabled():
        return
    default = 0.0 if has_image else 0.5
    try:
        target = float(os.environ.get("QWEN4_LORA_SCALE_VISION" if has_image else "QWEN4_LORA_SCALE_TEXT", default))
    except ValueError:
        target = default
    if not math.isfinite(target):
        target = default
    with _LORA_SCALE_LOCK:
        if _LAST_LORA_SCALE == target:
            return
        _LAST_LORA_SCALE = None
        try:
            req = urllib.request.Request(
                f"{UPSTREAM_BASE}/lora-adapters",
                data=json.dumps([{"id": 0, "scale": target}]).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    _LAST_LORA_SCALE = target
                    print(f"[LoRA-Auto] mode={'VISION' if has_image else 'TEXT'} -> scale={target:.2f}", flush=True)
        except (OSError, ValueError):
            # An unconfigured upstream may have no adapter.
            pass


class PlanAProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[PlanA-Proxy] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_cors_headers(self):
        if CORS_ORIGIN and self.headers.get("Origin") == CORS_ORIGIN:
            self.send_header("Access-Control-Allow-Origin", CORS_ORIGIN)
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Vary", "Origin")

    def _allow_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None or (CORS_ORIGIN and origin == CORS_ORIGIN):
            return True
        self.send_error(403, "Browser origin is not allowed")
        return False

    def do_OPTIONS(self):
        if not self._allow_origin():
            return
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            # Check upstream health too
            upstream_ok = False
            try:
                with urllib.request.urlopen(f"{UPSTREAM_BASE}/health", timeout=3) as r:
                    upstream_ok = r.status == 200
            except Exception:
                pass
            body = json.dumps(
                {
                    "status": "ok" if upstream_ok else "upstream_unavailable",
                    "proxy": "qwen4-planA-auto-python",
                    "upstream": UPSTREAM_BASE,
                }
            ).encode("utf-8")
            self.send_response(200 if upstream_ok else 503)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/v1/models"):
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen4-35b-a3b-planA-solver",
                            "object": "model",
                            "owned_by": "local-qwen4-planA",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # Passthrough other GETs
        try:
            with urllib.request.urlopen(f"{UPSTREAM_BASE}{self.path}", timeout=30) as r:
                body = r.read()
                self.send_response(r.status)
                self._send_cors_headers()
                self.send_header("Content-Type", r.headers.get("Content-Type", "application/octet-stream"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except Exception as e:
            body = json.dumps({"error": {"message": f"Upstream error: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        global _LAST_LORA_SCALE
        if not self._allow_origin():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError("Content-Length must be non-negative")
            raw_body = self.rfile.read(length) if length else b"{}"
            req_json = json.loads(raw_body.decode("utf-8"))
        except Exception as e:
            body = json.dumps({"error": {"message": f"Invalid JSON: {e}"}}).encode("utf-8")
            self.send_response(400)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/lora-adapters", "/v1/lora-adapters"):
            with _LORA_REQUEST_LOCK:
                with _LORA_SCALE_LOCK:
                    _LAST_LORA_SCALE = None
                self._passthrough_post(raw_body)
            return
        if path != "/v1/chat/completions":
            self._passthrough_post(raw_body)
            return

        if not isinstance(req_json, dict) or not isinstance(req_json.get("messages"), list) or not all(
            isinstance(message, dict) for message in req_json["messages"]
        ):
            self.send_error(400, "Expected a JSON object with a messages array")
            return
        if _lora_auto_enabled():
            # The adapter is upstream-global, including during visual preflight and follow-up turns.
            with _LORA_REQUEST_LOCK:
                _sync_dynamic_lora_scale(_req_has_image(req_json))
                self._handle_chat(req_json)
        else:
            self._handle_chat(req_json)

    def _handle_chat(self, req_json: dict):
        upstream_payload, enable_verify, omega_raw_bytes = prepare_upstream_payload(req_json)
        is_stream = bool(req_json.get("stream", False))
        client_model = req_json.get("model", "qwen4-35b-a3b-planA-solver")

        if is_stream:
            self._handle_streaming(upstream_payload, client_model, enable_verify, omega_raw_bytes)
        else:
            self._handle_non_streaming(upstream_payload, client_model, enable_verify, omega_raw_bytes)

    def _passthrough_post(self, raw_body: bytes):
        req = urllib.request.Request(
            f"{UPSTREAM_BASE}{self.path}",
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
                self.send_response(r.status)
                self._send_cors_headers()
                self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except Exception as e:
            body = json.dumps({"error": {"message": f"Upstream error: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def _handle_non_streaming(self, t1_payload: dict, client_model: str, enable_verify: bool, omega_raw_bytes: bytes | None = None):
        force_deep = bool(t1_payload.pop("_qwen4_deep", False))
        t1_payload["stream"] = False
        t1_payload.pop("stream_options", None)
        try:
            req1 = urllib.request.Request(
                f"{UPSTREAM_BASE}/v1/chat/completions",
                data=json.dumps(t1_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req1, timeout=600) as r1:
                d1 = json.loads(r1.read().decode("utf-8", errors="replace"))
        except Exception as e:
            body = json.dumps({"error": {"message": f"Upstream llama-server error: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        choice1 = d1["choices"][0]
        t1_content = choice1["message"].get("content") or ""
        py_code = extract_python_block(t1_content) if enable_verify else ""

        if py_code or force_deep:
            rc, py_out, py_ms, crops1 = (
                exec_run_omega_python(py_code, omega_raw_bytes) if py_code else (-1, "(初版无可执行 Python)", 0.0, [])
            )
            self.log_message("Auto-Python ran %d lines in %.1fms (rc=%d, crops=%d)", len(py_code.splitlines()), py_ms, rc, len(crops1))
            if not crops1 and needs_red_team_escalation(rc, py_out, force_deep=force_deep):
                # Skip redundant Turn-2 and go straight to bounded-budget Route 7.1 Red-Blue-Judge!
                self.log_message("Auto-Python escalating directly to Route 7.1 Red-Blue-Judge (rc=%d, deep=%s)", rc, force_deep)
                rb_report, u_rb = run_red_team_adversarial(t1_payload, t1_content, rc, py_out)
                merged_u = merge_usage(d1.get("usage"), u_rb)
                d1["choices"][0]["message"]["content"] = (
                    f"{t1_content}\n\n---\n"
                    f"> **⚡ 本地 Python 自动验算**（耗时 `{py_ms} ms`，`exit_code={rc}`）\n"
                    f"```text\n{py_out}\n```\n\n{rb_report}"
                )
            else:
                t2_payload = build_turn2_payload(t1_payload, t1_content, rc, py_out, crops=crops1 if crops1 else None)
                t2_payload["stream"] = False
                t2_content = ""
                u2 = None
                try:
                    req2 = urllib.request.Request(
                        f"{UPSTREAM_BASE}/v1/chat/completions",
                        data=json.dumps(t2_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=600) as r2:
                        d2 = json.loads(r2.read().decode("utf-8", errors="replace"))
                    t2_content = d2["choices"][0]["message"].get("content") or ""
                    u2 = d2.get("usage")
                except Exception as e:
                    t2_content = f"（自动复核调用异常：{e}）"

                merged_u = merge_usage(d1.get("usage"), u2)

                if crops1:
                    code2 = extract_python_block(t2_content)
                    final_txt = (
                        f"> **🔬 Plan Ω 视觉放大与像素对称校验**（回传 `{len(crops1)}` 张 6× 原像素放大图，耗时 `{py_ms} ms`）\n"
                        f"```text\n{py_out}\n```\n\n{t2_content}"
                    )
                    if force_deep:
                        rc2, out2, _ = exec_run_python(code2) if code2 else (-1, "(裁图复核无可执行 Python)", 0.0)
                        report, u_rb = run_red_team_adversarial(t1_payload, t2_content, rc2, out2)
                        merged_u = merge_usage(merged_u, u_rb)
                        final_txt += "\n\n" + report
                    elif code2:
                        rc2, py_out2, py_ms2 = exec_run_python(code2)
                        self.log_message("Plan Ω Turn-3 conservation check ran in %.1fms (rc=%d)", py_ms2, rc2)
                        t3_payload = build_turn2_payload(t2_payload, t2_content, rc2, py_out2, crops=None)
                        t3_payload["stream"] = False
                        t3_content = ""
                        u3 = None
                        try:
                            req3 = urllib.request.Request(
                                f"{UPSTREAM_BASE}/v1/chat/completions",
                                data=json.dumps(t3_payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(req3, timeout=360) as r3:
                                d3 = json.loads(r3.read().decode("utf-8", errors="replace"))
                            t3_content = d3["choices"][0]["message"].get("content") or ""
                            u3 = d3.get("usage")
                        except Exception as e:
                            t3_content = f"（最终守恒复核调用异常：{e}）"
                        merged_u = merge_usage(merged_u, u3)
                        final_txt += (
                            f"\n\n---\n"
                            f"> **⚡ Plan Ω 最终物理守恒验算**（耗时 `{py_ms2} ms`，`exit_code={rc2}`）\n"
                            f"```text\n{py_out2}\n```\n"
                            f"**🔍 终审结论：**\n\n{t3_content}"
                        )
                    d1["choices"][0]["message"]["content"] = final_txt
                else:
                    d1["choices"][0]["message"]["content"] = (
                        f"{t1_content}\n\n---\n"
                        f"> **⚡ 本地 Python 自动验算**（耗时 `{py_ms} ms`，`exit_code={rc}`）\n"
                        f"```text\n{py_out}\n```\n"
                        f"**🔍 自动复核结论：**\n\n{t2_content}"
                    )

            if merged_u:
                d1["usage"] = merged_u

        d1["model"] = client_model
        body = json.dumps(d1, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_streaming(self, t1_payload: dict, client_model: str, enable_verify: bool, omega_raw_bytes: bytes | None = None):
        force_deep = bool(t1_payload.pop("_qwen4_deep", False))
        t1_payload["stream"] = True
        t1_payload["stream_options"] = {"include_usage": True}

        req1 = urllib.request.Request(
            f"{UPSTREAM_BASE}/v1/chat/completions",
            data=json.dumps(t1_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            resp1 = urllib.request.urlopen(req1, timeout=480)
        except Exception as e:
            body = json.dumps({"error": {"message": f"Cannot reach llama-server at {UPSTREAM_BASE}: {e}"}}).encode("utf-8")
            self.send_response(502)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        cid = f"chatcmpl-plana-{int(time.time()*1000)}"
        created = int(time.time())
        t1_content_parts = []
        u1 = None
        last_finish = "stop"

        try:
            with resp1:
                for raw_line in resp1:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    cid = chunk.get("id", cid)
                    created = chunk.get("created", created)
                    if chunk.get("usage"):
                        u1 = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        last_finish = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        t1_content_parts.append(delta["content"])
                    # Forward delta live, holding back finish_reason until after Python check
                    if delta:
                        self.wfile.write(make_chunk(cid, created, client_model, delta, finish_reason=None))
                        self.wfile.flush()

            t1_content = "".join(t1_content_parts)
            py_code = extract_python_block(t1_content) if enable_verify else ""
            u2 = None

            if py_code or force_deep:
                rc, py_out, py_ms, crops1 = (
                    exec_run_omega_python(py_code, omega_raw_bytes) if py_code else (-1, "(初版无可执行 Python)", 0.0, [])
                )
                self.log_message("Auto-Python (SSE) ran %d lines in %.1fms (rc=%d, crops=%d)", len(py_code.splitlines()), py_ms, rc, len(crops1))
                if not crops1 and needs_red_team_escalation(rc, py_out, force_deep=force_deep):
                    self.log_message("Auto-Python (SSE) escalating to Route 7.1 Red-Blue-Judge (rc=%d)", rc)
                    banner = (
                        f"\n\n---\n"
                        f"> **⚡ 本地 Python 自动验算**（耗时 `{py_ms} ms`，`exit_code={rc}`）\n"
                        f"```text\n{py_out}\n```\n"
                    )
                    self.wfile.write(make_chunk(cid, created, client_model, {"content": banner}, finish_reason=None))
                    self.wfile.flush()
                    rb_report, u2 = run_red_team_adversarial(t1_payload, t1_content, rc, py_out)
                    self.wfile.write(make_chunk(cid, created, client_model, {"content": rb_report}, finish_reason=None))
                    self.wfile.flush()
                    t2_payload = None
                elif crops1:
                    banner = (
                        f"\n\n---\n"
                        f"> **🔬 Plan Ω 视觉放大与像素对称校验**（回传 `{len(crops1)}` 张 6× 原像素放大图，耗时 `{py_ms} ms`）\n"
                        f"```text\n{py_out}\n```\n\n"
                    )
                    self.wfile.write(make_chunk(cid, created, client_model, {"content": banner}, finish_reason=None))
                    self.wfile.flush()
                    t2_payload = build_turn2_payload(t1_payload, t1_content, rc, py_out, crops=crops1)
                else:
                    banner = (
                        f"\n\n---\n"
                        f"> **⚡ 本地 Python 自动验算**（耗时 `{py_ms} ms`，`exit_code={rc}`）\n"
                        f"```text\n{py_out}\n```\n"
                        f"**🔍 自动复核结论：**\n\n"
                    )
                    self.wfile.write(make_chunk(cid, created, client_model, {"content": banner}, finish_reason=None))
                    self.wfile.flush()
                    t2_payload = build_turn2_payload(t1_payload, t1_content, rc, py_out, crops=None)

                if t2_payload is not None:
                    t2_payload["stream"] = True
                    t2_payload["stream_options"] = {"include_usage": True}
                    req2 = urllib.request.Request(
                        f"{UPSTREAM_BASE}/v1/chat/completions",
                        data=json.dumps(t2_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    last_ping = time.time()
                    t2_parts = []
                    try:
                        with urllib.request.urlopen(req2, timeout=600) as resp2:
                            for raw_line in resp2:
                                line = raw_line.decode("utf-8", errors="replace").strip()
                                if not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    ch2 = json.loads(data_str)
                                except Exception:
                                    continue
                                if ch2.get("usage"):
                                    u2 = ch2["usage"]
                                c2s = ch2.get("choices") or []
                                if not c2s:
                                    continue
                                d2 = c2s[0].get("delta") or {}
                                if d2.get("content"):
                                    t2_parts.append(d2["content"])
                                    self.wfile.write(
                                        make_chunk(cid, created, client_model, {"content": d2["content"]}, finish_reason=None)
                                    )
                                    self.wfile.flush()
                                elif time.time() - last_ping > 2.0:
                                    self.wfile.write(b": verify-thinking\n\n")
                                    self.wfile.flush()
                                    last_ping = time.time()
                    except Exception as e:
                        err_txt = f"（自动复核调用异常：{e}）"
                        self.wfile.write(make_chunk(cid, created, client_model, {"content": err_txt}, finish_reason=None))
                        self.wfile.flush()

                # Plan Ω Turn 3 (SSE): if Turn 2 followed visual crops and produced a final conservation check block
                if crops1:
                    t2_full = "".join(t2_parts)
                    code2 = extract_python_block(t2_full)
                    if force_deep:
                        rc2, out2, _ = exec_run_python(code2) if code2 else (-1, "(裁图复核无可执行 Python)", 0.0)
                        report, u_rb = run_red_team_adversarial(t1_payload, t2_full, rc2, out2)
                        u2 = merge_usage(u2, u_rb)
                        self.wfile.write(make_chunk(cid, created, client_model, {"content": "\n\n" + report}))
                        self.wfile.flush()
                    elif code2:
                        rc2, py_out2, py_ms2 = exec_run_python(code2)
                        self.log_message("Plan Ω Turn-3 (SSE) ran in %.1fms (rc=%d)", py_ms2, rc2)
                        banner3 = (
                            f"\n\n---\n"
                            f"> **⚡ Plan Ω 最终物理守恒验算**（耗时 `{py_ms2} ms`，`exit_code={rc2}`）\n"
                            f"```text\n{py_out2}\n```\n"
                            f"**🔍 终审结论：**\n\n"
                        )
                        self.wfile.write(make_chunk(cid, created, client_model, {"content": banner3}, finish_reason=None))
                        self.wfile.flush()
                        t3_payload = build_turn2_payload(t2_payload, t2_full, rc2, py_out2, crops=None)
                        t3_payload["stream"] = True
                        t3_payload["stream_options"] = {"include_usage": True}
                        req3 = urllib.request.Request(
                            f"{UPSTREAM_BASE}/v1/chat/completions",
                            data=json.dumps(t3_payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        last_ping = time.time()
                        u3 = None
                        try:
                            with urllib.request.urlopen(req3, timeout=360) as resp3:
                                for raw_line in resp3:
                                    line = raw_line.decode("utf-8", errors="replace").strip()
                                    if not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    try:
                                        ch3 = json.loads(data_str)
                                    except Exception:
                                        continue
                                    if ch3.get("usage"):
                                        u3 = ch3["usage"]
                                    c3s = ch3.get("choices") or []
                                    if not c3s:
                                        continue
                                    d3 = c3s[0].get("delta") or {}
                                    if d3.get("content"):
                                        self.wfile.write(
                                            make_chunk(cid, created, client_model, {"content": d3["content"]}, finish_reason=None)
                                        )
                                        self.wfile.flush()
                                    elif time.time() - last_ping > 2.0:
                                        self.wfile.write(b": verify-thinking\n\n")
                                        self.wfile.flush()
                                        last_ping = time.time()
                        except Exception as e:
                            err_txt = f"（最终守恒复核调用异常：{e}）"
                            self.wfile.write(make_chunk(cid, created, client_model, {"content": err_txt}, finish_reason=None))
                            self.wfile.flush()
                        u2 = merge_usage(u2, u3)

            merged = merge_usage(u1, u2)
            self.wfile.write(make_chunk(cid, created, client_model, {}, finish_reason=last_finish))
            if merged:
                usage_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": client_model,
                    "choices": [],
                    "usage": merged,
                }
                self.wfile.write(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as e:
            self.log_message("Stream error: %s", e)


def main():
    global UPSTREAM_BASE
    parser = argparse.ArgumentParser(description="Qwen4 Plan-A Auto-Python Verification Proxy")
    parser.add_argument("--host", default=LISTEN_HOST)
    parser.add_argument("--port", type=int, default=LISTEN_PORT)
    parser.add_argument("--upstream", default=UPSTREAM_BASE)
    args = parser.parse_args()
    if PY_TIMEOUT < 1 or PY_MEMORY_MIB < 0:
        parser.error("QWEN4_PY_TIMEOUT must be positive and QWEN4_PY_MEMORY_MIB must be non-negative")
    if PY_NO_NETWORK and (not sys.platform.startswith("linux") or not shutil.which("unshare")):
        parser.error("QWEN4_PY_NO_NETWORK=1 requires Linux and util-linux unshare")
    if PY_MEMORY_MIB and sys.platform == "win32":
        parser.error("QWEN4_PY_MEMORY_MIB requires POSIX resource limits")

    UPSTREAM_BASE = args.upstream.rstrip("/")

    server = ThreadingHTTPServer((args.host, args.port), PlanAProxyHandler)
    print(f"============================================================", flush=True)
    print(f"  Qwen4 Plan-A 免感自动 Python 验算代理已启动", flush=True)
    print(f"  监听地址: http://{args.host}:{args.port}/v1", flush=True)
    print(f"  上游模型: {UPSTREAM_BASE}", flush=True)
    print(f"============================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
