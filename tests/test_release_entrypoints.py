import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_windows_tuned_arguments_keep_affinity_and_separate_lora_path(tmp_path):
    lora = tmp_path / "model with spaces.gguf"
    env = {**os.environ, "QWEN4_LLAMA_PORT": "8090", "QWEN4_PROXY_PORT": "8091"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "launch_champion.py"), "--model-dir", str(tmp_path),
         "--lora", str(lora), "--dry-run"], cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    config = json.loads(result.stdout)
    args = config["llama_server"]
    assert "--lora-scaled" not in args
    for flag, value in {
        "--lora": str(lora), "--cpu-mask": "0x00005555", "--cpu-strict": "1",
        "-t": "8", "-tb": "16", "--moe-cache-mib": "4096", "--spec-draft-n-max": "4",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert config["proxy"][-1] == "http://127.0.0.1:8090"


def test_hell_bench_v1_packaged_images():
    from PIL import Image

    suite = ROOT / "benchmarks" / "hell_bench_v1.json"
    problems = json.loads(suite.read_text(encoding="utf-8"))
    paths = [Path(problem["image"]) for problem in problems if problem["image"]]
    assert len(paths) == 3
    for path in paths:
        assert not path.is_absolute()
        with Image.open(suite.parent / path) as image:
            image.verify()


def test_v4_cli_rejects_invalid_recipe_before_gpu_initialization(tmp_path):
    script = ROOT / "training_scripts" / "g4_phase8_stem_rft_v4_midlayer_mm_final.py"
    result = subprocess.run(
        [sys.executable, str(script), "--rank", "0"], cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "--rank must be positive" in result.stderr
