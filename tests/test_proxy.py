import base64
import io
import json
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from src import qwen4_planA_proxy as proxy


@pytest.mark.parametrize("content, expected", [
    ("text mentioning image_url", False),
    ([None, {"type": "text", "text": "figure"}], False),
    ([{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}], True),
    ([{"type": "input_image"}], True),
])
def test_image_detection(content, expected):
    assert proxy._req_has_image({"messages": [None, {"content": content}]}) is expected


def test_lora_scale_switch_caches_only_success(monkeypatch):
    monkeypatch.setattr(proxy, "_LAST_LORA_SCALE", None)
    monkeypatch.setenv("QWEN4_LORA_AUTO", "1")
    monkeypatch.delenv("QWEN4_LORA_SCALE_TEXT", raising=False)
    monkeypatch.setenv("QWEN4_LORA_SCALE_VISION", "nan")
    calls = []

    def post(req, timeout):
        assert req.full_url == proxy.UPSTREAM_BASE + "/lora-adapters"
        assert req.get_method() == "POST"
        calls.append(json.loads(req.data))
        if len(calls) == 1:
            raise urllib.error.URLError("timeout")
        return UpstreamResponse()

    monkeypatch.setattr(proxy.urllib.request, "urlopen", post)
    proxy._sync_dynamic_lora_scale(False)
    assert proxy._LAST_LORA_SCALE is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(proxy._sync_dynamic_lora_scale, [False] * 8))
    proxy._sync_dynamic_lora_scale(True)
    monkeypatch.setenv("QWEN4_LORA_AUTO", "0")
    proxy._sync_dynamic_lora_scale(False)
    assert calls == [[{"id": 0, "scale": scale}] for scale in (0.5, 0.5, 0.0)]


def test_lora_scale_is_held_for_the_whole_chat(monkeypatch):
    monkeypatch.setenv("QWEN4_LORA_AUTO", "1")
    first_running, second_waiting, release_first = [threading.Event() for _ in range(3)]
    seen = []
    monkeypatch.setattr(proxy, "_sync_dynamic_lora_scale", lambda image: seen.append(("set", image)))

    class ObservedLock:
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            if self.lock.locked():
                second_waiting.set()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    monkeypatch.setattr(proxy, "_LORA_REQUEST_LOCK", ObservedLock())

    def chat(req):
        is_image = proxy._req_has_image(req)
        seen.append(("chat", is_image))
        if not is_image:
            first_running.set()
            assert release_first.wait(5)

    text = handler({"messages": [{"content": "plain text"}]})
    image = handler({"messages": [{"content": [{"type": "input_image"}]}]})
    text._handle_chat = image._handle_chat = chat
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(text.do_POST)
        assert first_running.wait(5)
        two = pool.submit(image.do_POST)
        try:
            assert second_waiting.wait(5)
            assert seen == [("set", False), ("chat", False)]
        finally:
            release_first.set()
        one.result(timeout=5)
        two.result(timeout=5)
    assert seen == [("set", False), ("chat", False), ("set", True), ("chat", True)]


@pytest.mark.parametrize("mode, rc, output, deep, expected", [
    ("auto", 0, "PASS", False, False),
    ("auto", 0, "FAIL", False, True),
    ("auto", 1, "AssertionError", False, True),
    ("auto", 1, "Traceback\nNameError", False, False),
    ("auto", 0, "PASS", True, True),
    ("off", 1, "FAIL", False, False),
    ("off", 0, "PASS", True, True),
    ("always", 0, "", False, True),
])
def test_red_team_escalation(monkeypatch, mode, rc, output, deep, expected):
    monkeypatch.setattr(proxy, "RED_TEAM_MODE", mode)
    assert proxy.needs_red_team_escalation(rc, output, deep) is expected


def test_payload_preserves_client_budget_and_treats_deep_as_a_command():
    messages = [{"role": "user", "content": [{"type": "text", "text": "/DEEP solve"}]}]
    payload, _, _ = proxy.prepare_upstream_payload({
        "messages": messages, "max_tokens": 888, "reasoning_budget": 300, "reasoning_effort": "medium",
        "_qwen4_deep": False,
    })
    assert payload["_qwen4_deep"] is True
    assert payload["max_tokens"] == 888
    assert "reasoning_budget" not in payload and "reasoning_effort" not in payload
    assert payload["messages"][-1]["content"][0]["text"] == "solve"
    assert messages[0]["content"][0]["text"] == "/DEEP solve"
    ordinary, _, _ = proxy.prepare_upstream_payload({
        "messages": [{"role": "user", "content": "See https://example.invalid/deep-learning"}],
        "reasoning_effort": "high", "_qwen4_deep": True,
    })
    assert "_qwen4_deep" not in ordinary and ordinary["reasoning_effort"] == "high"


def test_sanitize_python_and_numpy_trapz():
    assert proxy._sanitize_py_code("−3 + 2–1") == "-3 + 2-1"
    rc, out, _ = proxy.exec_run_python(
        "assert np.trapz(np.array([−2., 0., 2.])) == 0\n"
        'print("compatible")'
    )
    assert rc == 0, out
    assert "compatible" in out


def test_isolated_python_loads_numerical_packages_without_secret(monkeypatch):
    monkeypatch.setattr(proxy, "PY_ISOLATED", True)
    monkeypatch.setenv("TEST_RELEASE_SECRET", "not for the child")
    rc, out, _ = proxy.exec_run_python(
        "import os, sys, numpy, scipy, sympy, PIL\n"
        "assert sys.flags.isolated\nassert 'TEST_RELEASE_SECRET' not in os.environ\n"
        "print('isolated')"
    )
    assert rc == 0, out
    assert "isolated" in out


def test_crop_has_sixfold_zoom_and_blue_ticks(monkeypatch):
    monkeypatch.setattr(proxy, "PY_ISOLATED", True)
    source = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(source, "PNG")
    rc, out, _, crops = proxy.exec_run_omega_python('save_crop("detail", 250, 250, 750, 750)',
                                                  source.getvalue())
    assert rc == 0, out
    (name, url), = crops
    assert name == "00_detail.png"
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as crop:
        assert crop.size == (28 + 40 * 6, 34 + 30 * 6)
        blue = (20, 90, 190)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert crop.getpixel((28 + round(239 * fraction), 29)) == blue
            assert crop.getpixel((23, 34 + round(179 * fraction))) == blue


class UpstreamResponse(io.BytesIO):
    status = 200


def response(content, stream):
    if stream:
        return UpstreamResponse(
            proxy.make_chunk("id", 100, "upstream", {"content": content})
            + proxy.make_chunk("id", 100, "upstream", {}, finish_reason="stop", usage={"total_tokens": 10})
            + b"data: [DONE]\n\n"
        )
    return UpstreamResponse(json.dumps({
        "choices": [{"message": {"content": content}}], "usage": {"total_tokens": 10},
    }).encode())


def handler(body=None, origin=None):
    handler = proxy.PlanAProxyHandler.__new__(proxy.PlanAProxyHandler)
    raw = json.dumps(body).encode()
    handler.headers = {"Content-Length": str(len(raw))}
    if origin is not None:
        handler.headers["Origin"] = origin
    handler.path = "/v1/chat/completions"
    handler.rfile = io.BytesIO(raw)
    handler.wfile = io.BytesIO()
    handler.status = None
    handler.send_response = lambda status: setattr(handler, "status", status)
    handler.send_error = lambda status, *args: setattr(handler, "status", status)
    handler.send_header = handler.end_headers = handler.log_message = lambda *args: None
    return handler


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case, expected_budgets", [
    ("pass", [500, 1536]),
    ("typo", [500, 3072]),
    ("assertion", [500, 2560, 4096]),
    ("deep", [500, 2560, 4096]),
    ("deep_no_code", [500, 2560, 4096]),
    ("crop", [500, 12288, 1536]),
    ("deep_crop", [500, 12288, 2560, 4096]),
])
def test_streaming_and_non_streaming_route_parity(monkeypatch, stream, case, expected_budgets):
    calls = []
    def upstream(req, timeout):
        payload = json.loads(req.data)
        calls.append(payload)
        caps = payload.get("max_tokens")
        if caps == 500:
            text = "Turn 1" if case == "deep_no_code" else "Turn 1\n```python\nprint(1)\n```"
        elif caps == 12288:
            text = "Cropped answer\n```python\nprint(2)\n```"
        else:
            text = "Final verification"
        return response(text, payload["stream"])

    has_crop = case.endswith("crop")
    rc, out = {"assertion": (1, "AssertionError"), "typo": (1, "NameError")}.get(case, (0, "PASS"))
    monkeypatch.setattr(proxy, "RED_TEAM_MODE", "auto")
    monkeypatch.setattr(proxy.urllib.request, "urlopen", upstream)
    monkeypatch.setenv("QWEN4_LORA_AUTO", "0")
    monkeypatch.setattr(proxy, "exec_run_omega_python", lambda *a: (
        rc, out, 2.5, [("crop.png", "data:image/png;base64,AA==")] if has_crop else [],
    ))
    monkeypatch.setattr(proxy, "exec_run_python", lambda *a: (0, "PASS", 1.0))
    request = handler({
        "messages": [{"role": "user", "content": "/deep solve" if case.startswith("deep") else "solve"}],
        "model": "local", "stream": stream, "max_tokens": 500,
        "reasoning_budget": 300, "reasoning_effort": "medium",
    })
    request.do_POST()
    assert request.status == 200
    assert [p.get("max_tokens") for p in calls] == expected_budgets
    assert all("reasoning_budget" not in p and "_qwen4_deep" not in p for p in calls)
    assert all(p.get("reasoning_effort", "high") in ("low", "high") for p in calls)
    assert ("红蓝军三角对抗".encode() in request.wfile.getvalue()) == (2560 in expected_budgets)
    if stream:
        assert request.wfile.getvalue().endswith(b"data: [DONE]\n\n")
    else:
        assert json.loads(request.wfile.getvalue())["model"] == "local"


def test_browser_origin_is_rejected_before_chat(monkeypatch):
    monkeypatch.setattr(proxy, "CORS_ORIGIN", "")
    request = handler({"messages": []}, origin="https://example.invalid")
    request._handle_chat = lambda req: pytest.fail("Browser request reached the chat handler")
    request.do_POST()
    assert request.status == 403
