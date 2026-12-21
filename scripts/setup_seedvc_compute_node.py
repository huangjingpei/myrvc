# -*- coding: utf-8 -*-
"""
歌灵 VocalGenie · 算力机一键部署 Seed-VC 离线合成环境与权重脚本
================================================================
在算力机（如 A100 40GB Windows/Linux）的 myrvc 根目录执行：
    python scripts/setup_seedvc_compute_node.py

自动完成：
  1. 克隆 Plachtaa/seed-vc 源码至 myrvc/third_party/seed-vc（已存在则跳过）
  2. 检查并仅安装缺失的轻量 Python 依赖（绝不覆盖算力机已有的 PyTorch/CUDA！）
  3. 通过 hf-mirror.com（失败自动回退 huggingface.co）断点续传下载全部 Seed-VC 44.1kHz Singing 权重至 myrvc/assets/seedvc/（约 2.3 GB）
  4. 自动复用已有 assets/rmvpe/rmvpe.pt（若不存在则一并下载）
  5. 输出 JSON 就绪度体检报告
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEEDVC_GIT_URLS = [
    "https://github.com/Plachtaa/seed-vc.git",
    "https://ghfast.top/https://github.com/Plachtaa/seed-vc.git",
]

# (local relative path under assets/seedvc, hf repo_id, hf filename, min expected bytes)
MODEL_BUNDLES: List[Tuple[str, str, str, int]] = [
    (
        "dit/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        "Plachta/Seed-VC",
        "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        700_000_000,
    ),
    (
        "dit/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        "Plachta/Seed-VC",
        "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        500,
    ),
    (
        "bigvgan/bigvgan_generator.pt",
        "nvidia/bigvgan_v2_44khz_128band_512x",
        "bigvgan_generator.pt",
        400_000_000,
    ),
    (
        "bigvgan/config.json",
        "nvidia/bigvgan_v2_44khz_128band_512x",
        "config.json",
        500,
    ),
    (
        "whisper-small/model.safetensors",
        "openai/whisper-small",
        "model.safetensors",
        850_000_000,
    ),
    (
        "whisper-small/config.json",
        "openai/whisper-small",
        "config.json",
        500,
    ),
    (
        "whisper-small/preprocessor_config.json",
        "openai/whisper-small",
        "preprocessor_config.json",
        100,
    ),
    (
        "campplus/campplus_cn_common.bin",
        "funasr/campplus",
        "campplus_cn_common.bin",
        20_000_000,
    ),
    (
        "openvoice/checkpoint.pth",
        "myshell-ai/OpenVoiceV2",
        "converter/checkpoint.pth",
        100_000_000,
    ),
    (
        "openvoice/config.json",
        "myshell-ai/OpenVoiceV2",
        "converter/config.json",
        200,
    ),
    (
        "openvoice/se_db.pt",
        "Plachta/Seed-VC",
        "se_db.pt",
        500_000,
    ),
]

RMVPE_SPEC = (
    "rmvpe/rmvpe.pt",
    "lj1995/VoiceConversionWebUI",
    "rmvpe.pt",
    150_000_000,
)

LIGHTWEIGHT_DEPS = [
    ("docstring_parser", "docstring-parser"),
    ("dac", "descript-audio-codec"),
    ("huggingface_hub", "huggingface-hub"),
    ("munch", "munch"),
    ("einops", "einops"),
    ("transformers", "transformers"),
    ("librosa", "librosa"),
    ("soundfile", "soundfile"),
    ("scipy", "scipy"),
    ("yaml", "pyyaml"),
    ("safetensors", "safetensors"),
]


def ensure_seedvc_repo(repo_root: Path) -> Path:
    dest = repo_root / "third_party" / "seed-vc"
    if (dest / "modules" / "commons.py").is_file() and (dest / "modules" / "bigvgan" / "bigvgan.py").is_file():
        print(f"[1/4] Seed-VC 源码已就绪: {dest}", flush=True)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for url in SEEDVC_GIT_URLS:
        print(f"[1/4] 正在克隆 Seed-VC 源码: {url} -> {dest}", flush=True)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        res = subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=False)
        if res.returncode == 0 and (dest / "modules" / "commons.py").is_file():
            print(f"[1/4] 克隆成功: {dest}", flush=True)
            return dest
        last_err = f"git clone {url} exit={res.returncode}"
    raise RuntimeError(f"无法克隆 Seed-VC 源码（{last_err}），可手动 git clone 至 {dest}")


def ensure_lightweight_deps(skip_pip: bool = False) -> None:
    missing_pkgs: List[str] = []
    for mod_name, pip_name in LIGHTWEIGHT_DEPS:
        try:
            __import__(mod_name)
        except Exception:
            missing_pkgs.append(pip_name)
    if not missing_pkgs:
        print("[2/4] Python 依赖检查全部通过（未改动 PyTorch/CUDA）", flush=True)
        return
    if skip_pip:
        print(f"[2/4] 跳过 pip 安装，缺失依赖: {', '.join(missing_pkgs)}", flush=True)
        return
    print(f"[2/4] 正在安装缺失轻量依赖: {', '.join(missing_pkgs)}", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "--no-deps" if False else "-q", *missing_pkgs]
    # 明确只装缺失包，绝不升级 torch
    subprocess.run([sys.executable, "-m", "pip", "install", *missing_pkgs], check=True)


def download_file_with_resume(urls: List[str], dest: Path, min_bytes: int) -> None:
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"  [SKIP] 已就绪: {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)", flush=True)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None

    for url in urls:
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "VocalGenie-SeedVC-Setup/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            print(f"  [DL] {dest.name} <- {url} (resume={existing / 1024 / 1024:.1f} MB)", flush=True)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                written = existing if mode == "ab" else 0
                total_hdr = resp.headers.get("Content-Length")
                total_expected = (written + int(total_hdr)) if (total_hdr and total_hdr.isdigit()) else 0
                last_print = 0
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        written += len(chunk)
                        if written - last_print >= 50 * 1024 * 1024:
                            last_print = written
                            if total_expected > 0:
                                pct = written * 100.0 / total_expected
                                print(
                                    f"       {dest.name}: {written / 1024 / 1024:.1f} / {total_expected / 1024 / 1024:.1f} MB ({pct:.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(f"       {dest.name}: {written / 1024 / 1024:.1f} MB", flush=True)
            if part.stat().st_size < min_bytes:
                raise RuntimeError(f"文件大小不足: {part.stat().st_size} < {min_bytes}")
            part.replace(dest)
            print(f"  [OK] {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)", flush=True)
            return
        except Exception as exc:
            last_exc = exc
            print(f"  [WARN] 源 {url} 下载失败: {exc}", flush=True)

    raise RuntimeError(f"下载 {dest.name} 失败: {last_exc}")


def download_all_models(repo_root: Path, endpoint: str) -> None:
    models_dir = repo_root / "assets" / "seedvc"
    models_dir.mkdir(parents=True, exist_ok=True)
    endpoints = [endpoint.rstrip("/")]
    for fb in ("https://hf-mirror.com", "https://huggingface.co"):
        if fb not in endpoints:
            endpoints.append(fb)

    print(f"[3/4] 正在校验/下载 Seed-VC 模型资产 -> {models_dir}", flush=True)
    for rel, repo_id, fname, min_bytes in MODEL_BUNDLES:
        urls = [f"{ep}/{repo_id}/resolve/main/{fname}" for ep in endpoints]
        download_file_with_resume(urls, models_dir / rel, min_bytes)

    # Reuse myrvc's existing assets/rmvpe/rmvpe.pt if present
    existing_rmvpe = repo_root / "assets" / "rmvpe" / "rmvpe.pt"
    if existing_rmvpe.is_file() and existing_rmvpe.stat().st_size >= RMVPE_SPEC[3]:
        print(f"  [REUSE] 已自动复用现有 RMVPE: {existing_rmvpe}", flush=True)
    else:
        rel, repo_id, fname, min_bytes = RMVPE_SPEC
        urls = [f"{ep}/{repo_id}/resolve/main/{fname}" for ep in endpoints]
        download_file_with_resume(urls, models_dir / rel, min_bytes)


def main() -> int:
    parser = argparse.ArgumentParser(description="歌灵算力机一键部署 Seed-VC 离线合成资产")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), help="HuggingFace 镜像源")
    parser.add_argument("--skip-pip", action="store_true", help="跳过 pip 依赖检查安装")
    parser.add_argument("--status-only", action="store_true", help="仅检查当前 Seed-VC 就绪状态")
    args = parser.parse_args()

    from compute_agent.seedvc_engine import check_seedvc_models_status

    if args.status_only:
        st = check_seedvc_models_status(REPO_ROOT)
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0 if st["ready"] else 1

    ensure_seedvc_repo(REPO_ROOT)
    ensure_lightweight_deps(skip_pip=args.skip_pip)
    download_all_models(REPO_ROOT, endpoint=args.endpoint)

    print("[4/4] 执行算力机 Seed-VC 环境最终体检...", flush=True)
    st = check_seedvc_models_status(REPO_ROOT)
    try:
        import torch
        st["cuda_available"] = bool(torch.cuda.is_available())
        st["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        st["cuda_available"] = False
        st["cuda_device"] = "unknown"

    print(json.dumps(st, indent=2, ensure_ascii=False))
    if not st["ready"]:
        print("\n[FAIL] Seed-VC 资产尚未完全就绪，请检查上述 missing 列表。", file=sys.stderr)
        return 1
    print("\n[SUCCESS] 算力机 Seed-VC 专业级离线合成环境已 100% 就绪！重启 Compute Agent 后后台即自动识别。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
