#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
myrvc 算力机专用 .vgfeat 共享特征提取器（Type-A 端侧合成格式 v1）+ vocal_intervals.json 生成器。

核心约束：
1. 严格对齐 VocalGenie `scripts/extract_vgfeat.py` 与 C++ `RvcPipeline`：
   - 64 字节 VGFT v1 二进制头（schema = `rvc_v2_cv768_rmvpe`）
   - 48 Hz 5 阶 Butterworth 高通滤波（filtfilt, padlen=18）
   - 分块 + 1.0s 镜像反射上下文 padding
   - ContentVec 50 Hz (768-D, Per-Frame U8 仿射量化)
   - RMVPE 100 Hz F0（严格保留 f0 == 0.0 无声帧，绝不线性插值，确保气声与清辅音自然无机械感）
   - 100 Hz RMS 能量包络
2. 后端优先级：
   - 首选 `assets/vgfeat/` 中的 FP32 ONNX（content_encoder.onnx + pitch_estimator.onnx），与本地母带提取 100% 同源；
   - 若尚未拷贝上述 ONNX 文件，自动回退复用本仓库已安装的 PyTorch `assets/hubert_base/` + `assets/rmvpe/rmvpe.pt`。
3. 显存与内存安全：
   - 顺序加载 ContentVec -> 提取完立即释放 -> 加载 RMVPE -> 提取完立即释放；
   - CUDAExecutionProvider 强制配置 `gpu_mem_limit` 与 `arena_extend_strategy=kSameAsRequested`；
   - 关闭 `RVC_CUDA_GRAPH=0`，杜绝与训练车道同卡并发时的 CUDA Graph 死锁。
"""
from __future__ import annotations

import gc
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
try:
    from compute_agent.song_separator import preload_venv_cuda_dlls
    preload_venv_cuda_dlls()
except Exception:
    pass
import onnxruntime as ort
from scipy.signal import filtfilt, resample_poly

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MAGIC = b"VGFT"
FORMAT_VERSION = 1
SCHEMA_ID = b"rvc_v2_cv768_rmvpe\x00\x00"  # 20 bytes

# 与 models/rvc/manifest.json 严格一致的 48 Hz 5 阶 Butterworth 高通系数（fs=16000）
DEFAULT_HP_B = np.array(
    [
        0.9699606451838447,
        -4.849803225919223,
        9.699606451838447,
        -9.699606451838447,
        4.849803225919223,
        -0.9699606451838447,
    ],
    dtype=np.float64,
)
DEFAULT_HP_A = np.array(
    [
        1.0,
        -4.939001819168364,
        9.757863526739543,
        -9.639544849413458,
        4.761506797356209,
        -0.9408236532054606,
    ],
    dtype=np.float64,
)
DEFAULT_HP_PADLEN = 18


def build_bounded_ort_providers(
    device: str = "auto",
    gpu_id: int = 0,
    gpu_mem_limit_mb: int = 6144,
) -> List[Any]:
    available = ort.get_available_providers()
    mode = (device or "auto").strip().lower()
    if mode == "cpu":
        return ["CPUExecutionProvider"]

    cuda_opts: Dict[str, Any] = {"device_id": int(gpu_id)}
    if gpu_mem_limit_mb and gpu_mem_limit_mb > 0:
        cuda_opts["gpu_mem_limit"] = int(gpu_mem_limit_mb) * 1024 * 1024
        cuda_opts["arena_extend_strategy"] = "kSameAsRequested"

    providers: List[Any] = []
    if mode in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        providers.append(("CUDAExecutionProvider", cuda_opts))
    elif mode == "cuda":
        raise RuntimeError(f"未检测到 CUDAExecutionProvider（可用: {available}）")
    if mode in ("auto", "dml") and "DmlExecutionProvider" in available:
        providers.append(("DmlExecutionProvider", {"device_id": int(gpu_id)}))
    providers.append("CPUExecutionProvider")
    return providers


def load_mel_basis(vgfeat_dir: Path, manifest: Optional[Dict[str, Any]] = None) -> np.ndarray:
    mel_cfg = (manifest or {}).get("mel", {})
    n_mels = int(mel_cfg.get("n_mels", 128))
    n_bins = int(mel_cfg.get("n_bins", 513))
    n_fft = int(mel_cfg.get("n_fft", 1024))
    mel_file = vgfeat_dir / str(mel_cfg.get("file", "mel_basis_128x513.f32"))
    if mel_file.is_file() and mel_file.stat().st_size == n_mels * n_bins * 4:
        return np.fromfile(str(mel_file), dtype=np.float32).reshape(n_mels, n_bins)
    import librosa

    return librosa.filters.mel(
        sr=16000,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=float(mel_cfg.get("fmin_hz", 30.0)),
        fmax=float(mel_cfg.get("fmax_hz", 8000.0)),
        htk=bool(mel_cfg.get("htk", True)),
    ).astype(np.float32)


def compute_mel(audio16: np.ndarray, mel_basis: np.ndarray, n_fft: int = 1024, hop: int = 160) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    padded = np.pad(audio16, (n_fft // 2, n_fft // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop] * win
    mag = np.abs(np.fft.rfft(frames, axis=-1)).T.astype(np.float32)
    mel = np.log(np.maximum(mel_basis @ mag, 1e-5)).astype(np.float32)
    return mel[None, :, :]


def mono16_from_48k_audio(audio: np.ndarray, sr: int, target_frames_48k: Optional[int] = None) -> Tuple[np.ndarray, int]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    if sr == 48000:
        total_frames_48k = int(target_frames_48k) if target_frames_48k else int(len(arr))
        if len(arr) > total_frames_48k:
            arr = arr[:total_frames_48k]
        elif len(arr) < total_frames_48k:
            arr = np.pad(arr, (0, total_frames_48k - len(arr)))
        mono16 = resample_poly(arr, 1, 3).astype(np.float32)
    else:
        total_frames_48k = (
            int(target_frames_48k) if target_frames_48k else int(round(len(arr) * 48000.0 / float(sr)))
        )
        g = int(np.gcd(sr, 16000))
        mono16 = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)

    expected_16k = (total_frames_48k * 16000) // 48000
    if len(mono16) > expected_16k:
        mono16 = mono16[:expected_16k]
    elif len(mono16) < expected_16k:
        mono16 = np.pad(mono16, (0, expected_16k - len(mono16)))
    return np.ascontiguousarray(mono16, dtype=np.float32), total_frames_48k


def build_vocal_intervals(
    f0_100hz: np.ndarray,
    rms_100hz: np.ndarray,
    total_frames_48k: int,
    rms_gate_db: float = -42.0,
    merge_gap_sec: float = 0.60,
    pad_sec: float = 0.15,
    min_duration_sec: float = 0.25,
) -> Dict[str, Any]:
    """
    复用 100 Hz F0 + RMS 包络生成客户端间奏门控区间。
    严格匹配 C++ `audio_engine_session_backend.cpp` JSON 格式：
    `{"vocal_intervals": [{"begin_frame": <48k>, "end_frame": <48k>}, ...]}`
    """
    n = min(len(f0_100hz), len(rms_100hz))
    if n == 0 or total_frames_48k <= 0:
        return {"vocal_intervals": []}

    peak = float(np.max(rms_100hz[:n]))
    if peak <= 1e-6:
        return {"vocal_intervals": []}

    abs_thresh = float(10.0 ** (rms_gate_db / 20.0))
    rel_thresh = peak * 0.025  # 约 -32 dB relative to vocal peak
    eff_thresh = max(abs_thresh, min(rel_thresh, 0.02))
    active = (rms_100hz[:n] >= eff_thresh) | ((f0_100hz[:n] > 0.0) & (rms_100hz[:n] >= abs_thresh * 0.5))

    raw_spans: List[Tuple[int, int]] = []
    in_seg = False
    start_idx = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            start_idx = i
        elif not flag and in_seg:
            in_seg = False
            raw_spans.append((start_idx, i))
    if in_seg:
        raw_spans.append((start_idx, n))

    if not raw_spans:
        return {"vocal_intervals": []}

    # 1. 过滤极短噪声毛刺
    min_frames_100 = max(1, int(round(min_duration_sec * 100.0)))
    gap_frames_100 = max(1, int(round(merge_gap_sec * 100.0)))
    pad_frames_100 = max(0, int(round(pad_sec * 100.0)))

    # 先合并极近间隔（如辅音停顿），再过滤毛刺，最后扩边保护呼吸头尾
    merged: List[List[int]] = []
    for s, e in raw_spans:
        if merged and (s - merged[-1][1]) <= gap_frames_100:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    filtered = [[s, e] for s, e in merged if (e - s) >= min_frames_100]
    if not filtered:
        return {"vocal_intervals": []}

    padded: List[List[int]] = []
    for s, e in filtered:
        ps = max(0, s - pad_frames_100)
        pe = min(n, e + pad_frames_100)
        if padded and ps <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], pe)
        else:
            padded.append([ps, pe])

    # 100 Hz -> 48000 Hz（每 10ms 帧 = 480 samples）
    items: List[Dict[str, int]] = []
    for s, e in padded:
        bf = max(0, min(total_frames_48k, int(s * 480)))
        ef = max(bf, min(total_frames_48k, int(e * 480)))
        if ef > bf:
            items.append({"begin_frame": bf, "end_frame": ef})
    return {"vocal_intervals": items}


def _iter_chunks(total_len: int, chunk_samples: int, pad_samples: int):
    num_chunks = max(1, (total_len + chunk_samples - 1) // chunk_samples)
    for idx in range(num_chunks):
        seg_start = idx * chunk_samples
        seg_end = min(total_len, seg_start + chunk_samples)
        seg_len = seg_end - seg_start
        win_start = seg_start - pad_samples
        win_end = seg_end + pad_samples
        left_pad = max(0, -win_start)
        right_pad = max(0, win_end - total_len)
        yield idx, num_chunks, seg_start, seg_end, seg_len, max(0, win_start), min(total_len, win_end), left_pad, right_pad


def _make_window(filtered16: np.ndarray, c_start: int, c_end: int, left_pad: int, right_pad: int) -> np.ndarray:
    core = filtered16[c_start:c_end]
    if left_pad > 0 or right_pad > 0:
        if len(core) > 1:
            mode = "reflect" if (left_pad < len(core) and right_pad < len(core)) else "edge"
        else:
            mode = "constant"
        win16 = np.pad(core, (left_pad, right_pad), mode=mode)
    else:
        win16 = core
    return np.ascontiguousarray(win16, dtype=np.float32)


def _extract_with_onnx(
    vgfeat_dir: Path,
    manifest: Optional[Dict[str, Any]],
    filtered16: np.ndarray,
    n_feat_total: int,
    n_f0_total: int,
    chunk_samples: int,
    pad_samples: int,
    device: str,
    gpu_id: int,
    gpu_mem_limit_mb: int,
    progress_cb: Optional[Callable[[str, int], None]],
) -> Tuple[np.ndarray, np.ndarray]:
    comps = (manifest or {}).get("components", {})
    ce_cfg = comps.get("content_encoder", {})
    pe_cfg = comps.get("pitch_estimator", {})
    ce_path = vgfeat_dir / str(ce_cfg.get("file", "content_encoder.onnx"))
    pe_path = vgfeat_dir / str(pe_cfg.get("file", "pitch_estimator.onnx"))
    mel_basis = load_mel_basis(vgfeat_dir, manifest)
    n_fft = int((manifest or {}).get("mel", {}).get("n_fft", 1024))
    hop = int((manifest or {}).get("mel", {}).get("hop_samples", 160))

    providers = build_bounded_ort_providers(device=device, gpu_id=gpu_id, gpu_mem_limit_mb=gpu_mem_limit_mb)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))

    total_len = len(filtered16)
    full_feat50 = np.zeros((n_feat_total, 768), dtype=np.float32)
    full_f0_100 = np.zeros(n_f0_total, dtype=np.float32)

    # 1) 顺序加载 ContentVec，提完立即释放显存
    if progress_cb:
        progress_cb("加载 FP32 ContentVec (ONNX) 提取 50Hz 音素特征...", 68)
    cv_sess = ort.InferenceSession(str(ce_path), opts, providers=providers)
    try:
        cv_in = ce_cfg.get("input", {}).get("name") or cv_sess.get_inputs()[0].name
        for idx, num_chunks, seg_start, seg_end, seg_len, cs, ce, lp, rp in _iter_chunks(total_len, chunk_samples, pad_samples):
            win16 = _make_window(filtered16, cs, ce, lp, rp)
            cv_out = cv_sess.run(None, {cv_in: win16[None, :]})[0][0]
            pad_f50 = pad_samples // 320
            seg_f50_start = seg_start // 320
            seg_f50_want = min(n_feat_total - seg_f50_start, (seg_len + 319) // 320)
            avail_50 = max(0, len(cv_out) - pad_f50)
            copy_50 = min(seg_f50_want, avail_50)
            if copy_50 > 0:
                full_feat50[seg_f50_start : seg_f50_start + copy_50] = cv_out[pad_f50 : pad_f50 + copy_50]
                if copy_50 < seg_f50_want:
                    full_feat50[seg_f50_start + copy_50 : seg_f50_start + seg_f50_want] = cv_out[pad_f50 + copy_50 - 1]
            if progress_cb and (idx == num_chunks - 1 or (idx + 1) % max(1, num_chunks // 4) == 0):
                pct = 68 + int(((idx + 1) / num_chunks) * 12)
                progress_cb(f"ContentVec 特征提取 {idx + 1}/{num_chunks}", pct)
    finally:
        del cv_sess
        gc.collect()

    # 2) 加载 RMVPE，提完立即释放显存（严格保留 f0 == 0.0 无声帧）
    if progress_cb:
        progress_cb("加载 FP32 RMVPE (ONNX) 提取 100Hz 音高曲线...", 80)
    f0_sess = ort.InferenceSession(str(pe_path), opts, providers=providers)
    try:
        f0_in = pe_cfg.get("input", {}).get("name") or f0_sess.get_inputs()[0].name
        for idx, num_chunks, seg_start, seg_end, seg_len, cs, ce, lp, rp in _iter_chunks(total_len, chunk_samples, pad_samples):
            win16 = _make_window(filtered16, cs, ce, lp, rp)
            mel = compute_mel(win16, mel_basis, n_fft=n_fft, hop=hop)
            f0_out = f0_sess.run(None, {f0_in: mel})[0][0]
            pad_f100 = pad_samples // 160
            seg_f100_start = seg_start // 160
            seg_f100_want = min(n_f0_total - seg_f100_start, seg_len // 160)
            avail_100 = max(0, len(f0_out) - pad_f100)
            copy_100 = min(seg_f100_want, avail_100)
            if copy_100 > 0:
                seg_f0 = np.asarray(f0_out[pad_f100 : pad_f100 + copy_100], dtype=np.float32)
                full_f0_100[seg_f100_start : seg_f100_start + copy_100] = np.where(
                    np.isfinite(seg_f0) & (seg_f0 > 0.0), seg_f0, 0.0
                )
            if progress_cb and (idx == num_chunks - 1 or (idx + 1) % max(1, num_chunks // 4) == 0):
                pct = 80 + int(((idx + 1) / num_chunks) * 10)
                progress_cb(f"RMVPE 音高提取 {idx + 1}/{num_chunks}", pct)
    finally:
        del f0_sess
        gc.collect()

    return full_feat50, full_f0_100


def _extract_with_pytorch_native(
    repo_root: Path,
    filtered16: np.ndarray,
    n_feat_total: int,
    n_f0_total: int,
    chunk_samples: int,
    pad_samples: int,
    device: str,
    gpu_id: int,
    progress_cb: Optional[Callable[[str, int], None]],
) -> Tuple[np.ndarray, np.ndarray]:
    os.environ["RVC_CUDA_GRAPH"] = "0"
    import torch
    import torch.nn.functional as F
    from infer.hubert import extract_hubert_features, hubert_audio_requires_normalization, load_hubert_model
    from infer.rmvpe import RMVPE

    use_cuda = device != "cpu" and torch.cuda.is_available()
    dev = f"cuda:{int(gpu_id)}" if use_cuda else "cpu"
    total_len = len(filtered16)
    full_feat50 = np.zeros((n_feat_total, 768), dtype=np.float32)
    full_f0_100 = np.zeros(n_f0_total, dtype=np.float32)

    if progress_cb:
        progress_cb(f"加载原生 PyTorch ContentVec ({dev}) 提取 50Hz 特征...", 68)
    do_norm = hubert_audio_requires_normalization()
    hub_model = load_hubert_model(dev, is_half=False)
    try:
        for idx, num_chunks, seg_start, seg_end, seg_len, cs, ce, lp, rp in _iter_chunks(total_len, chunk_samples, pad_samples):
            win16 = _make_window(filtered16, cs, ce, lp, rp)
            t_in = torch.from_numpy(win16).float()
            if do_norm:
                with torch.no_grad():
                    t_in = F.layer_norm(t_in, t_in.shape)
            t_in = t_in.view(1, -1).to(dev)
            with torch.no_grad():
                cv_out = extract_hubert_features(hub_model, t_in, "v2", padding_mask=None).squeeze(0).float().cpu().numpy()
            pad_f50 = pad_samples // 320
            seg_f50_start = seg_start // 320
            seg_f50_want = min(n_feat_total - seg_f50_start, (seg_len + 319) // 320)
            avail_50 = max(0, len(cv_out) - pad_f50)
            copy_50 = min(seg_f50_want, avail_50)
            if copy_50 > 0:
                full_feat50[seg_f50_start : seg_f50_start + copy_50] = cv_out[pad_f50 : pad_f50 + copy_50]
                if copy_50 < seg_f50_want:
                    full_feat50[seg_f50_start + copy_50 : seg_f50_start + seg_f50_want] = cv_out[pad_f50 + copy_50 - 1]
            if progress_cb and (idx == num_chunks - 1 or (idx + 1) % max(1, num_chunks // 4) == 0):
                progress_cb(f"ContentVec 特征提取 {idx + 1}/{num_chunks}", 68 + int(((idx + 1) / num_chunks) * 12))
    finally:
        del hub_model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    if progress_cb:
        progress_cb(f"加载原生 PyTorch RMVPE ({dev}) 提取 100Hz 音高...", 80)
    rmvpe_path = repo_root / "assets" / "rmvpe" / "rmvpe.pt"
    rmvpe = RMVPE(str(rmvpe_path), is_half=False, device=dev)
    try:
        for idx, num_chunks, seg_start, seg_end, seg_len, cs, ce, lp, rp in _iter_chunks(total_len, chunk_samples, pad_samples):
            win16 = _make_window(filtered16, cs, ce, lp, rp)
            f0_out = np.asarray(rmvpe.infer_from_audio(win16, thred=0.03), dtype=np.float32)
            pad_f100 = pad_samples // 160
            seg_f100_start = seg_start // 160
            seg_f100_want = min(n_f0_total - seg_f100_start, seg_len // 160)
            avail_100 = max(0, len(f0_out) - pad_f100)
            copy_100 = min(seg_f100_want, avail_100)
            if copy_100 > 0:
                seg_f0 = f0_out[pad_f100 : pad_f100 + copy_100]
                full_f0_100[seg_f100_start : seg_f100_start + copy_100] = np.where(
                    np.isfinite(seg_f0) & (seg_f0 > 0.0), seg_f0, 0.0
                )
            if progress_cb and (idx == num_chunks - 1 or (idx + 1) % max(1, num_chunks // 4) == 0):
                progress_cb(f"RMVPE 音高提取 {idx + 1}/{num_chunks}", 80 + int(((idx + 1) / num_chunks) * 10))
    finally:
        del rmvpe
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return full_feat50, full_f0_100


def extract_vgfeat_and_intervals(
    repo_root: Path,
    dry_vocal_path: Path,
    out_vgfeat_path: Path,
    out_intervals_path: Optional[Path] = None,
    target_frames_48k: Optional[int] = None,
    chunk_sec: float = 12.0,
    device: str = "auto",
    gpu_id: int = 0,
    gpu_mem_limit_mb: int = 6144,
    rms_gate_db: float = -42.0,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    vgfeat_dir = Path(repo_root) / "assets" / "vgfeat"
    manifest: Optional[Dict[str, Any]] = None
    manifest_file = vgfeat_dir / "manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    hp = (manifest or {}).get("preprocess", {}).get("highpass", {})
    b_hp = np.array(hp["b"], dtype=np.float64) if "b" in hp else DEFAULT_HP_B
    a_hp = np.array(hp["a"], dtype=np.float64) if "a" in hp else DEFAULT_HP_A
    padlen = int(hp.get("padlen", DEFAULT_HP_PADLEN))

    audio, sr = sf.read(str(dry_vocal_path), dtype="float32")
    mono16, total_frames_48k = mono16_from_48k_audio(audio, int(sr), target_frames_48k=target_frames_48k)
    duration_sec = total_frames_48k / 48000.0
    if duration_sec < 5.0:
        raise ValueError(f"NO_VOCAL_DETECTED: 音频时长过短 ({duration_sec:.2f}s < 5.0s)")

    n_f0_total = max(1, len(mono16) // 160)
    n_feat_total = max(1, (n_f0_total + 1) // 2)
    rms_100hz = np.zeros(n_f0_total, dtype=np.float32)
    trimmed = mono16[: n_f0_total * 160].reshape(n_f0_total, 160)
    rms_100hz[:] = np.sqrt(np.mean(trimmed * trimmed, axis=1))

    eff_padlen = min(padlen, max(0, len(mono16) - 1))
    filtered16 = filtfilt(b_hp, a_hp, mono16.astype(np.float64), padlen=eff_padlen).astype(np.float32)

    chunk_samples = max(3200, (int(round(chunk_sec * 16000)) // 320) * 320)
    pad_samples = 16000

    ce_onnx = vgfeat_dir / str((manifest or {}).get("components", {}).get("content_encoder", {}).get("file", "content_encoder.onnx"))
    pe_onnx = vgfeat_dir / str((manifest or {}).get("components", {}).get("pitch_estimator", {}).get("file", "pitch_estimator.onnx"))
    hubert_pt = Path(repo_root) / "assets" / "hubert_base" / "config.json"
    rmvpe_pt = Path(repo_root) / "assets" / "rmvpe" / "rmvpe.pt"

    if ce_onnx.is_file() and pe_onnx.is_file():
        backend = "onnx"
        full_feat50, full_f0_100 = _extract_with_onnx(
            vgfeat_dir, manifest, filtered16, n_feat_total, n_f0_total,
            chunk_samples, pad_samples, device, gpu_id, gpu_mem_limit_mb, progress_cb,
        )
    elif hubert_pt.is_file() and rmvpe_pt.is_file():
        backend = "pytorch_native"
        full_feat50, full_f0_100 = _extract_with_pytorch_native(
            Path(repo_root), filtered16, n_feat_total, n_f0_total,
            chunk_samples, pad_samples, device, gpu_id, progress_cb,
        )
    else:
        raise FileNotFoundError(
            "缺少 .vgfeat 提取模型：请放置 assets/vgfeat/{content_encoder.onnx, pitch_estimator.onnx} "
            "或确认 assets/hubert_base 与 assets/rmvpe/rmvpe.pt 完整"
        )

    voiced_frames = int(np.count_nonzero(full_f0_100 > 0.0))
    voiced_ratio = voiced_frames / float(max(1, n_f0_total))
    if voiced_frames < 20 or voiced_ratio < 0.005:
        raise ValueError(
            f"NO_VOCAL_DETECTED: 未检测到有效人声（有声帧 {voiced_frames}/{n_f0_total}, 占比 {voiced_ratio:.2%}），可能为纯音乐或静音文件"
        )

    # Per-frame U8 仿射量化（与 scripts/extract_vgfeat.py 完全一致）
    f_min = full_feat50.min(axis=1).astype(np.float32)
    f_max = full_feat50.max(axis=1).astype(np.float32)
    f_scale = np.maximum((f_max - f_min) / 255.0, 1e-8).astype(np.float32)
    feat_u8 = np.clip(np.rint((full_feat50 - f_min[:, None]) / f_scale[:, None]), 0, 255).astype(np.uint8)

    header = struct.pack(
        "<4sIIIIIIIIQ20s",
        MAGIC,
        FORMAT_VERSION,
        0,
        48000,
        50,
        100,
        768,
        n_feat_total,
        n_f0_total,
        total_frames_48k,
        SCHEMA_ID,
    )
    assert len(header) == 64

    out_vgfeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_vf = out_vgfeat_path.with_suffix(".vgfeat.tmp")
    try:
        with tmp_vf.open("wb") as fp:
            fp.write(header)
            fp.write(full_f0_100.astype(np.float32).tobytes())
            fp.write(rms_100hz.astype(np.float32).tobytes())
            fp.write(f_min.tobytes())
            fp.write(f_scale.tobytes())
            fp.write(feat_u8.tobytes())
        tmp_vf.replace(out_vgfeat_path)
    except Exception:
        tmp_vf.unlink(missing_ok=True)
        raise

    intervals_obj = build_vocal_intervals(
        full_f0_100, rms_100hz, total_frames_48k=total_frames_48k, rms_gate_db=rms_gate_db
    )
    if out_intervals_path is not None:
        out_intervals_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_iv = out_intervals_path.with_suffix(".json.tmp")
        tmp_iv.write_text(json.dumps(intervals_obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp_iv.replace(out_intervals_path)

    return {
        "backend": backend,
        "vgfeat_path": str(out_vgfeat_path),
        "vgfeat_size_bytes": int(out_vgfeat_path.stat().st_size),
        "total_frames_48k": int(total_frames_48k),
        "duration_sec": round(duration_sec, 3),
        "n_feat_50hz": int(n_feat_total),
        "n_f0_100hz": int(n_f0_total),
        "voiced_frames": voiced_frames,
        "voiced_ratio": round(voiced_ratio, 4),
        "interval_count": len(intervals_obj["vocal_intervals"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def check_vgfeat_models(repo_root: Path) -> Dict[str, Any]:
    vgfeat_dir = Path(repo_root) / "assets" / "vgfeat"
    ce_onnx = vgfeat_dir / "content_encoder.onnx"
    pe_onnx = vgfeat_dir / "pitch_estimator.onnx"
    hubert_pt = Path(repo_root) / "assets" / "hubert_base" / "config.json"
    rmvpe_pt = Path(repo_root) / "assets" / "rmvpe" / "rmvpe.pt"
    if ce_onnx.is_file() and pe_onnx.is_file():
        return {"ready": True, "backend": "onnx", "missing": []}
    if hubert_pt.is_file() and rmvpe_pt.is_file():
        return {
            "ready": True,
            "backend": "pytorch_native",
            "missing": [p.name for p in (ce_onnx, pe_onnx) if not p.is_file()],
        }
    return {
        "ready": False,
        "backend": "none",
        "missing": ["assets/vgfeat/content_encoder.onnx", "assets/vgfeat/pitch_estimator.onnx"],
    }
