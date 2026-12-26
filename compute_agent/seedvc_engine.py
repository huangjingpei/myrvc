# -*- coding: utf-8 -*-
"""
VocalGenie · Seed-VC 44.1kHz Singing DiT + BigVGAN v2 专业录音棚级离线歌声合成引擎（Studio v2）
============================================================================================
完整离线链路（独立子进程运行，单首完结后 100% 释放显存）：
  1. 歌唱感知参考干声优选（_frame_harmonicity_and_f0_fast + select_best_reference_window_with_meta）：
     - 自适应预归一化（兼容 -48 dB 手机轻录至 0 dBFS 强录）；
     - 基于谐波周期度 HNR、持续音占比、歌唱音域与频谱暖度（防挤嗓/防鼻音/防削波/防脉冲）自动优选
       用户最饱满自然的真实歌唱段落（绝不误选末尾朗读或挤嗓高音）；
     - 可选 Mel-Band-RoFormer 混合去混响（72% 湿 / 28% 干，去房间回声同时保留胸腔谐波厚度）；
     - 谐波门控精准剔除吸气、吸鼻涕、喷麦等非谐波杂音，完整乐句收尾（不截断尾字），零破坏性 EQ，
       稳定软限幅对齐至 -18.0 dBFS 有效响度（彻底杜绝单峰值拉低至 -26 dB 导致 mel2 欠驱动）。
  2. 编码器输入自适应电平对齐（-18 dBFS 工作副本）+ FP32 Whisper-small 居中滑窗语义提取（30s/10s 留中
     [5s..25s]，彻底杜绝 30s 边缘退化与轻录歌曲吞字）。
  3. RMVPE 音高提取 + 沙哑高音假掉零修复 + 外科级歌唱 F0 净化（sanitize_singing_f0：消除句尾低能量
     气声假八度尖叫与孤立 1~3 帧沙哑跳变，100% 保留真实颤音与滑音）。
  4. Seed-VC 44.1kHz Singing DiT 流匹配生成（Ampere+ 自动 BF16 零溢出精度 + 静音感知乐句边界分块 +
     1.5s Overlap-Discard + 120ms 余弦平滑拼接，绝不在歌词中间硬切）+ BigVGAN v2 声码器。
  5. 透明录音棚级 48kHz 母带人声链（自适应相对前瞻门控 + 单次克制音乐化 EQ + 动态分频去齿音 +
     轻压缩 + 相对响度匹配 + 默认干声输出 + MP3 编码前真峰值余量控制与编码后复核），独立试听与
     Android 端侧 StudioVocalChain 均自然圆润、不薄不刺、吐字清晰。
  6. 导出 48kHz 立体声 320kbps MP3（baked_vocal.mp3）严格对齐 VocalGenie CLOUD_BAKED 双轨引擎。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import types
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Lightweight stub so descript-audio-codec / audiotools never requires tensorboard at inference time
if "torch.utils.tensorboard" not in sys.modules:
    _tb = types.ModuleType("torch.utils.tensorboard")

    class _DummySummaryWriter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    _tb.SummaryWriter = _DummySummaryWriter  # type: ignore[attr-defined]
    sys.modules["torch.utils.tensorboard"] = _tb


REQUIRED_SEEDVC_FILES = {
    "dit_ckpt": "dit/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
    "dit_cfg": "dit/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
    "bigvgan_ckpt": "bigvgan/bigvgan_generator.pt",
    "bigvgan_cfg": "bigvgan/config.json",
    "whisper_weights": "whisper-small/model.safetensors",
    "whisper_cfg": "whisper-small/config.json",
    "whisper_preproc": "whisper-small/preprocessor_config.json",
    "campplus": "campplus/campplus_cn_common.bin",
}


def resolve_seedvc_repo_dir(repo_root: Path) -> Optional[Path]:
    """定位 Seed-VC 源码目录：优先环境变量 VG_SEEDVC_REPO_DIR，其次 myrvc/third_party/seed-vc。"""
    env_dir = (os.environ.get("VG_SEEDVC_REPO_DIR") or "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    root = Path(repo_root).resolve()
    candidates.extend([
        root / "third_party" / "seed-vc",
        root / "seed-vc",
        root.parent / "seedvc_poc" / "seed-vc",
    ])
    for cand in candidates:
        if (cand / "modules" / "commons.py").is_file() and (cand / "modules" / "bigvgan" / "bigvgan.py").is_file():
            return cand.resolve()
    return None


def resolve_seedvc_models_dir(repo_root: Path) -> Path:
    """定位 Seed-VC 模型资产目录：优先环境变量 VG_SEEDVC_MODELS_DIR，其次 myrvc/assets/seedvc。"""
    env_dir = (os.environ.get("VG_SEEDVC_MODELS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    root = Path(repo_root).resolve()
    default_dir = root / "assets" / "seedvc"
    if default_dir.is_dir():
        return default_dir.resolve()
    fallback = root.parent / "seedvc_poc" / "models"
    if fallback.is_dir():
        return fallback.resolve()
    return default_dir.resolve()


def resolve_rmvpe_path(repo_root: Path, models_dir: Path) -> Optional[Path]:
    """复用算力机已有的 assets/rmvpe/rmvpe.pt 或 assets/seedvc/rmvpe/rmvpe.pt。"""
    root = Path(repo_root).resolve()
    for cand in (
        models_dir / "rmvpe" / "rmvpe.pt",
        root / "assets" / "rmvpe" / "rmvpe.pt",
        root / "assets" / "rmvpe.pt",
    ):
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            return cand.resolve()
    return None


def check_seedvc_models_status(repo_root: Path) -> Dict[str, Any]:
    """供 /api/v1/health 与调度器实时检测 Seed-VC 代码仓与 5 组模型资产是否就绪（零重型库导入，防内存泄漏）。"""
    import importlib.util

    root = Path(repo_root).resolve()
    repo_dir = resolve_seedvc_repo_dir(root)
    models_dir = resolve_seedvc_models_dir(root)
    missing: List[str] = []

    if repo_dir is None:
        missing.append("third_party/seed-vc (Plachtaa/seed-vc)")

    for key, rel in REQUIRED_SEEDVC_FILES.items():
        p = models_dir / rel
        if not p.is_file() or p.stat().st_size < 16:
            missing.append(f"assets/seedvc/{rel}")

    rmvpe = resolve_rmvpe_path(root, models_dir)
    if rmvpe is None:
        missing.append("assets/rmvpe/rmvpe.pt")

    deps_ok = True
    missing_deps: List[str] = []
    for mod_name in (
        "torch", "torchaudio", "librosa", "transformers", "einops",
        "munch", "soundfile", "scipy", "yaml", "dac", "huggingface_hub",
    ):
        try:
            if importlib.util.find_spec(mod_name) is None:
                deps_ok = False
                missing_deps.append(mod_name)
        except Exception:
            deps_ok = False
            missing_deps.append(mod_name)

    return {
        "ready": bool(len(missing) == 0 and deps_ok),
        "repo_ready": repo_dir is not None,
        "repo_dir": str(repo_dir) if repo_dir else "",
        "models_dir": str(models_dir),
        "rmvpe_path": str(rmvpe) if rmvpe else "",
        "deps_ready": deps_ok,
        "missing_deps": missing_deps,
        "missing": missing,
    }


def _emit_stage(progress_cb: Optional[Callable[[str, int, str], None]], stage: str, pct: int, msg: str) -> None:
    if progress_cb is not None:
        progress_cb(stage, pct, msg)


def _find_ffmpeg(repo_root: Path) -> str:
    for cand in (
        Path(repo_root) / "ffmpeg.exe",
        Path(repo_root) / "ffmpeg",
        Path(shutil.which("ffmpeg") or ""),
    ):
        if cand and str(cand) and cand.is_file():
            return str(cand)
    return "ffmpeg"


def _load_audio_mono(
    path: Path,
    target_sr: int,
    repo_root: Path,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """健壮加载任意格式音频（wav/mp3/m4a/flac）为单声道 float32 numpy 数组。"""
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32)
        if diagnostics is not None:
            diagnostics["non_finite_samples"] = int(np.count_nonzero(~np.isfinite(data)))
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        if sr != target_sr:
            g = int(np.gcd(int(sr), int(target_sr)))
            data = resample_poly(data, int(target_sr) // g, int(sr) // g).astype(np.float32)
        return data
    except Exception:
        ff = _find_ffmpeg(repo_root)
        cmd = [
            ff, "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        data = np.frombuffer(res.stdout, dtype=np.float32).copy()
        if diagnostics is not None:
            diagnostics["non_finite_samples"] = int(np.count_nonzero(~np.isfinite(data)))
        return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def _peaking_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, Q: float) -> np.ndarray:
    if abs(gain_db) < 1e-3:
        return x.astype(np.float32)
    from scipy.signal import sosfiltfilt

    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / A
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _high_shelf_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, S: float = 0.7) -> np.ndarray:
    if abs(gain_db) < 1e-3:
        return x.astype(np.float32)
    from scipy.signal import sosfiltfilt

    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt(max(0.0, (A + 1.0 / A) * (1.0 / S - 1.0) + 2.0))
    sq = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _dynamic_deesser(
    x: np.ndarray,
    sr: int,
    low_hz: float = 6200.0,
    high_hz: float = 9500.0,
    max_reduce_db: float = 3.0,
) -> np.ndarray:
    """
    分频动态去齿音（零相位带通提取 + 齿音占比双判据）：
    仅在 s/sh/ch 等尖刺齿音瞬间平滑压低 6.2~9.5kHz 最多 3 dB，绝不误压元音或令声音发闷。
    """
    if len(x) < sr // 10 or max_reduce_db <= 0.1:
        return x.astype(np.float32)
    from scipy.signal import butter, sosfiltfilt

    nyq = sr * 0.5
    hi = min(high_hz, nyq * 0.92)
    if hi <= low_hz + 300.0:
        return x.astype(np.float32)

    sos_sib = butter(2, [low_hz, hi], btype="bandpass", fs=sr, output="sos")
    sib = sosfiltfilt(sos_sib, x.astype(np.float64)).astype(np.float32)

    hop = max(1, sr // 200)  # 5ms frames
    n_fr = max(1, len(x) // hop)
    sib_rms = np.sqrt(np.mean(sib[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    full_rms = np.sqrt(np.mean(x[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)

    active = full_rms[full_rms > np.percentile(full_rms, 50)]
    abs_thr = max(0.008, float(np.median(active)) * 0.14) if len(active) else 0.015

    ratio = sib_rms / (full_rms + 1e-6)
    gr_db = np.zeros(n_fr, dtype=np.float32)
    mask = (sib_rms > abs_thr) & (ratio > 0.24)
    if np.any(mask):
        over_db = 20.0 * np.log10(np.maximum(sib_rms[mask] / abs_thr, 1.0))
        ratio_w = np.clip((ratio[mask] - 0.24) / 0.26, 0.25, 1.0)
        gr_db[mask] = -np.minimum(max_reduce_db, over_db * 0.55 * ratio_w)

    # Smooth attack (5ms) / release (35ms)
    sm = np.zeros_like(gr_db)
    cur = 0.0
    for i, g in enumerate(gr_db):
        alpha = 0.70 if g < cur else 0.18
        cur = (1.0 - alpha) * cur + alpha * float(g)
        sm[i] = cur

    gains = (10.0 ** (sm / 20.0)).astype(np.float32)
    g_full = np.interp(
        np.arange(len(x), dtype=np.float32),
        np.arange(n_fr, dtype=np.float32) * hop + hop * 0.5,
        gains,
    )
    return (x - (1.0 - g_full) * sib).astype(np.float32)


def _dynamic_harshness_tamer(
    x: np.ndarray,
    sr: int,
    low_hz: float = 2800.0,
    high_hz: float = 4600.0,
    max_reduce_db: float = 2.4,
) -> np.ndarray:
    """
    动态中高频金属刺耳驯服器（2.8~4.6 kHz）：
    专门针对神经声码器（BigVGAN）在高音/长音处偶尔产生的金属管共振与机械塑料味，
    仅当该频段能量及能量占比同时偏高时平滑压低最多 2.4 dB，正常暖声中低音完全不衰减。
    """
    if len(x) < sr // 10 or max_reduce_db <= 0.1:
        return x.astype(np.float32)
    from scipy.signal import butter, sosfiltfilt

    nyq = sr * 0.5
    hi = min(high_hz, nyq * 0.85)
    if hi <= low_hz + 300.0:
        return x.astype(np.float32)

    sos_bp = butter(2, [low_hz, hi], btype="bandpass", fs=sr, output="sos")
    harsh = sosfiltfilt(sos_bp, x.astype(np.float64)).astype(np.float32)

    hop = max(1, sr // 100)  # 10ms frames
    n_fr = max(1, len(x) // hop)
    h_rms = np.sqrt(np.mean(harsh[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    f_rms = np.sqrt(np.mean(x[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)

    active = f_rms[f_rms > np.percentile(f_rms, 50)]
    abs_thr = max(0.010, float(np.median(active)) * 0.22) if len(active) else 0.02

    ratio = h_rms / (f_rms + 1e-6)
    gr_db = np.zeros(n_fr, dtype=np.float32)
    mask = (h_rms > abs_thr) & (ratio > 0.36)
    if np.any(mask):
        over_db = 20.0 * np.log10(np.maximum(h_rms[mask] / abs_thr, 1.0))
        ratio_w = np.clip((ratio[mask] - 0.36) / 0.28, 0.25, 1.0)
        gr_db[mask] = -np.minimum(max_reduce_db, over_db * 0.45 * ratio_w)

    # Smooth attack (10ms) / gentle release (65ms) so vocals stay organic
    sm = np.zeros_like(gr_db)
    cur = 0.0
    for i, g in enumerate(gr_db):
        alpha = 0.55 if g < cur else 0.14
        cur = (1.0 - alpha) * cur + alpha * float(g)
        sm[i] = cur

    gains = (10.0 ** (sm / 20.0)).astype(np.float32)
    g_full = np.interp(
        np.arange(len(x), dtype=np.float32),
        np.arange(n_fr, dtype=np.float32) * hop + hop * 0.5,
        gains,
    )
    return (x - (1.0 - g_full) * harsh).astype(np.float32)


def _subtle_analog_warmth(
    x: np.ndarray,
    sr: int,
    drive: float = 1.4,
    wet: float = 0.18,
) -> np.ndarray:
    """
    微量 Class-A 模拟话放偶次谐波暖色润色（约 -48 dB / 0.4% 偶次谐波甜点，接近经典电子管话放质感）：
    以极克制并联混合为神经声码器偏冷的数码谐波补上一丝温润厚度，零失真、零削波、零 DC 偏移。
    """
    if len(x) < 64 or wet <= 1e-4 or drive <= 1e-4:
        return x.astype(np.float32)
    from scipy.signal import butter, sosfiltfilt

    xf = x.astype(np.float64)
    # 轻微非对称软饱和（引入柔和偶次谐波 + 极轻奇次圆润压缩）
    u = drive * xf
    sat = np.tanh(u + 0.18 * (u * u)) / drive
    delta = sat - xf
    # 用 30Hz HPF 去掉非对称平方项带来的极微弱直流分量
    if len(delta) > 64:
        sos_dc = butter(2, 30.0, btype="highpass", fs=sr, output="sos")
        delta = sosfiltfilt(sos_dc, delta)
    return (xf + float(wet) * delta).astype(np.float32)


def _build_source_vocal_gate(
    ref_audio: np.ndarray,
    sr: int,
    f0_100: Optional[np.ndarray] = None,
    lookahead_ms: float = 80.0,
    hold_ms: float = 140.0,
    release_ms: float = 420.0,
    floor_gain: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    原唱干声能量 + RMVPE 基频（F0）双判据智能静音门限（10ms 帧网格）：
      1) 开头前奏（第一段连续 >= 60ms 真实歌唱基频之前）与无基频间奏采用严格漏音门限，
         彻底阻断原唱分离残留的 -35~-24 dB 伴奏漏音被 Seed-VC 脑补成杂音；
      2) 真实发声段及句尾长拖音区自动放宽至 -36.5 dB 轻门限，并叠加 80ms 提前开启 + 140ms 保持 + 420ms 柔和淡出，
         100% 保护气口、辅音字头与长拖腔尾音，绝不砍歌。
    """
    n = len(ref_audio)
    hop = max(1, sr // 100)  # 10ms -> 100 Hz
    n_fr = max(1, n // hop)
    ref_rms = np.sqrt(np.mean(ref_audio[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)

    p90_ref = float(np.percentile(ref_rms, 90)) if len(ref_rms) else 0.05
    act_thr = max(1e-4, p90_ref * 0.25)
    act_mask = ref_rms >= act_thr

    f0_aligned: Optional[np.ndarray] = None
    voiced_islands = np.zeros(n_fr, dtype=bool)
    first_voiced_frame = -1
    if f0_100 is not None and len(f0_100) > 0:
        f0_src = f0_100.astype(np.float32)
        if len(f0_src) >= n_fr:
            f0_aligned = f0_src[:n_fr]
        else:
            f0_aligned = np.pad(f0_src, (0, n_fr - len(f0_src)))

        # 仅保留连续 >= 60ms（6帧）的有效人声基频岛，过滤前奏打击乐/吉他引起的 1~3 帧孤立误触发
        raw_v = f0_aligned > 1.0
        idx = 0
        while idx < n_fr:
            if not raw_v[idx]:
                idx += 1
                continue
            end = idx
            while end < n_fr and raw_v[end]:
                end += 1
            if (end - idx) >= 6:
                voiced_islands[idx:end] = True
                if first_voiced_frame < 0:
                    first_voiced_frame = idx
            idx = end

    # 用真实有声段定标中位响度，防止前奏漏音或大片静音拉偏门限
    voiced_energy_mask = voiced_islands & (ref_rms >= max(1e-4, p90_ref * 0.12))
    if int(np.count_nonzero(voiced_energy_mask)) > 10:
        ref_act_med = float(np.median(ref_rms[voiced_energy_mask]))
    elif int(np.count_nonzero(act_mask)) > 10:
        ref_act_med = float(np.median(ref_rms[act_mask]))
    else:
        ref_act_med = max(0.02, p90_ref)

    # 在真实演唱岛周围扩展安全气口/辅音/长拖音保护区（前 250ms，后 550ms）
    near_vocal = np.zeros(n_fr, dtype=bool)
    if first_voiced_frame >= 0:
        v_indices = np.flatnonzero(voiced_islands)
        idx = 0
        while idx < len(v_indices):
            st = int(v_indices[idx])
            ed = st
            while idx + 1 < len(v_indices) and int(v_indices[idx + 1]) == ed + 1:
                idx += 1
                ed = int(v_indices[idx])
            near_vocal[max(0, st - 25) : min(n_fr, ed + 56)] = True
            idx += 1

    # 默认柔和门限（歌唱与句尾拖腔区）
    soft_lo = max(1e-4, ref_act_med * 0.015)   # ~ -36.5 dB
    soft_hi = max(soft_lo * 2.5, ref_act_med * 0.070)  # ~ -23.1 dB
    raw_gate = np.clip((ref_rms - soft_lo) / max(1e-6, soft_hi - soft_lo), 0.0, 1.0).astype(np.float32)

    intro_muted_frames = 0
    interlude_muted_frames = 0
    if first_voiced_frame >= 0:
        # 1) 前奏区（首句真实人声前 > 250ms）：除非能量极大（>= 30% 有效响度），否则彻底压净伴奏漏音
        intro_end = max(0, first_voiced_frame - 25)
        if intro_end > 0:
            intro_lo = max(soft_hi, ref_act_med * 0.24)
            intro_hi = max(intro_lo * 1.6, ref_act_med * 0.38)
            intro_gate = np.clip((ref_rms[:intro_end] - intro_lo) / max(1e-6, intro_hi - intro_lo), 0.0, 1.0)
            intro_muted_frames = int(np.count_nonzero((raw_gate[:intro_end] > 0.05) & (intro_gate < 0.05)))
            raw_gate[:intro_end] = np.minimum(raw_gate[:intro_end], intro_gate)

        # 2) 乐句间纯间奏/尾奏区（远离任何有声基频岛）：收紧门限屏蔽 -28dB 伴奏残响，同时放行真实强清辅音/喊唱
        outside = ~near_vocal
        if intro_end > 0:
            outside[:intro_end] = False
        if np.any(outside):
            strict_lo = max(soft_lo * 3.0, ref_act_med * 0.085)  # ~ -21.4 dB
            strict_hi = max(strict_lo * 2.0, ref_act_med * 0.19)  # ~ -14.4 dB
            strict_gate = np.clip((ref_rms[outside] - strict_lo) / max(1e-6, strict_hi - strict_lo), 0.0, 1.0)
            interlude_muted_frames = int(np.count_nonzero((raw_gate[outside] > 0.05) & (strict_gate < 0.05)))
            raw_gate[outside] = np.minimum(raw_gate[outside], strict_gate)

    # 前瞻开启（Lookahead Attack）：提前 80ms（8帧）打开，100% 保护字头爆破音与吸气
    la_frames = max(1, int(round(lookahead_ms / 10.0)))
    la_gate = raw_gate.copy()
    for shift in range(1, min(la_frames + 1, len(raw_gate))):
        la_gate[:-shift] = np.maximum(la_gate[:-shift], raw_gate[shift:])

    # 保持（Hold 140ms）+ 柔和指数淡出（Release 420ms）：彻底保护长音尾音自然渐弱
    hold_frames = max(0, int(round(hold_ms / 10.0)))
    rel_coeff = float(np.exp(-10.0 / max(20.0, release_ms)))  # ~0.976 for 420ms
    g_sm = np.zeros_like(la_gate)
    cur = 0.0
    hold_left = 0
    for i, val in enumerate(la_gate):
        vf = float(val)
        if vf >= cur:
            cur = vf
            if vf >= 0.35:
                hold_left = hold_frames
        elif hold_left > 0:
            hold_left -= 1
            cur = max(vf, cur)
        else:
            cur = max(vf, cur * rel_coeff)
        g_sm[i] = cur

    # 极轻度 3 帧平滑消除开关拐点咔哒声
    if len(g_sm) >= 5:
        g_sm = np.convolve(g_sm, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same").astype(np.float32)

    if floor_gain > 0.0:
        g_sm = floor_gain + (1.0 - floor_gain) * g_sm

    g_full = np.interp(
        np.arange(n, dtype=np.float32),
        np.arange(n_fr, dtype=np.float32) * hop + hop * 0.5,
        g_sm,
    ).astype(np.float32)

    stats = {
        "ref_act_med": round(ref_act_med, 5),
        "first_voiced_sec": round(first_voiced_frame * 0.01, 2) if first_voiced_frame >= 0 else -1.0,
        "intro_muted_frames": intro_muted_frames,
        "interlude_muted_frames": interlude_muted_frames,
        "open_ratio": round(float(np.mean(g_sm > 0.1)), 4),
    }
    return g_full, stats


def _soft_compressor(
    x: np.ndarray,
    sr: int,
    thresh_db: float = -20.0,
    ratio: float = 1.6,
    makeup_db: float = 0.5,
    knee_db: float = 6.0,
) -> np.ndarray:
    """透明软拐点人声压限器（LA-2A 风格 Soft-Knee，稳住主歌/副歌动态差且绝不抽吸发硬）。"""
    hop = max(1, sr // 100)  # 10ms
    n_fr = max(1, len(x) // hop)
    trimmed = x[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1)).astype(np.float32)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    half_knee = knee_db * 0.5
    diff = db - thresh_db
    gr_db = np.zeros_like(db)
    above = diff > half_knee
    in_knee = (diff > -half_knee) & (~above)
    slope = 1.0 - 1.0 / max(1.01, float(ratio))
    gr_db[above] = -diff[above] * slope
    if np.any(in_knee):
        t = diff[in_knee] + half_knee
        gr_db[in_knee] = -slope * (t * t) / (2.0 * max(1e-3, knee_db))
    gr_db = np.maximum(gr_db, -8.0)

    smooth_gr = np.zeros_like(gr_db)
    cur = 0.0
    for i, g in enumerate(gr_db):
        alpha = 0.45 if g < cur else 0.10
        cur = (1.0 - alpha) * cur + alpha * float(g)
        smooth_gr[i] = cur
    gains = (10.0 ** ((smooth_gr + makeup_db) / 20.0)).astype(np.float32)
    g_full = np.interp(
        np.arange(len(x), dtype=np.float32),
        np.arange(n_fr, dtype=np.float32) * hop + hop * 0.5,
        gains,
    )
    return (x * g_full).astype(np.float32)


def _studio_plate_reverb(
    mono: np.ndarray,
    sr: int,
    wet: float = 0.0,
    decay_sec: float = 1.05,
    predelay_ms: float = 24.0,
) -> np.ndarray:
    """Optional noise-IR stereo tail; disabled by default to keep consonants clean."""
    if wet <= 1e-4:
        return np.stack([mono, mono], axis=-1).astype(np.float32)
    from scipy.signal import butter, fftconvolve, sosfiltfilt

    rng = np.random.default_rng(42)
    ir_len = int(sr * decay_sec)
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    env = np.exp(-6.9 * t / decay_sec)
    onset = np.minimum(1.0, t / 0.018)
    ir_l = rng.standard_normal(ir_len).astype(np.float32) * env * onset
    ir_r = rng.standard_normal(ir_len).astype(np.float32) * env * onset

    sos_bp = butter(2, [260.0, 4800.0], btype="bandpass", fs=sr, output="sos")
    ir_l = sosfiltfilt(sos_bp, ir_l.astype(np.float64)).astype(np.float32)
    ir_r = sosfiltfilt(sos_bp, ir_r.astype(np.float64)).astype(np.float32)
    ir_l /= float(np.sqrt(np.sum(ir_l ** 2))) + 1e-9
    ir_r /= float(np.sqrt(np.sum(ir_r ** 2))) + 1e-9

    pd = int(sr * predelay_ms / 1000.0)
    wet_l = fftconvolve(mono, ir_l, mode="full")[: len(mono)]
    wet_r = fftconvolve(mono, ir_r, mode="full")[: len(mono)]
    if pd > 0 and pd < len(mono):
        wet_l = np.concatenate([np.zeros(pd, dtype=np.float32), wet_l[:-pd]])
        wet_r = np.concatenate([np.zeros(pd, dtype=np.float32), wet_r[:-pd]])

    out_l = mono + float(wet) * wet_l
    out_r = mono + float(wet) * wet_r
    return np.stack([out_l, out_r], axis=-1).astype(np.float32)


def _soft_limit(arr: np.ndarray, knee: float = 0.78, ceil: float = 0.89) -> np.ndarray:
    a = np.abs(arr)
    over = a > knee
    out = arr.copy()
    if np.any(over):
        excess = (a[over] - knee) / max(1e-6, ceil - knee)
        limited = knee + (ceil - knee) * np.tanh(excess)
        out[over] = np.sign(arr[over]) * limited
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def _estimate_true_peak(audio: np.ndarray, oversample: int = 4, block_frames: int = 96000) -> float:
    """Estimate inter-sample peak with polyphase oversampling and bounded memory."""
    from scipy.signal import resample_poly

    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0:
        return 0.0
    peak = max(float(np.max(x)), -float(np.min(x)))
    margin = 32
    for start in range(0, len(x), block_frames):
        end = min(len(x), start + block_frames)
        ext_start = max(0, start - margin)
        ext_end = min(len(x), end + margin)
        up = resample_poly(x[ext_start:ext_end], oversample, 1, axis=0)
        local_start = (start - ext_start) * oversample
        local_end = min(len(up), (end - ext_start) * oversample)
        if local_end > local_start:
            peak = max(peak, float(np.max(np.abs(up[local_start:local_end]))))
    return peak


def _guard_true_peak(
    audio: np.ndarray,
    ceiling_db: float = -2.0,
) -> Tuple[np.ndarray, float, float]:
    """Leave codec headroom using a 4x true-peak estimate; return audio and gain stats."""
    x = np.asarray(audio, dtype=np.float32)
    peak_before = _estimate_true_peak(x)
    ceiling = 10.0 ** (float(ceiling_db) / 20.0)
    gain = min(1.0, ceiling / max(peak_before, 1e-12))
    return (x * np.float32(gain)).astype(np.float32), peak_before, gain


def _measure_encoded_mp3(mp3_path: Path, ffmpeg: str, sr: int = 48000) -> Dict[str, float]:
    """Measure the decoded deliverable, rather than reporting pre-encode WAV levels."""
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(mp3_path),
        "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le",
        "-ar", str(sr), "-ac", "2", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    decoded = np.frombuffer(result.stdout, dtype=np.float32)
    if decoded.size == 0 or decoded.size % 2:
        raise RuntimeError("MP3 编码后复核失败：无法解码有效的 48kHz 立体声数据")
    decoded = decoded.reshape(-1, 2)
    sample_peak = 0.0
    clipped_samples = 0
    square_sum = 0.0
    block = max(1, sr * 4)
    for start in range(0, len(decoded), block):
        chunk = decoded[start : start + block]
        if not np.all(np.isfinite(chunk)):
            raise RuntimeError("MP3 编码后复核失败：解码数据包含 NaN 或 Inf")
        sample_peak = max(sample_peak, float(np.max(chunk)), -float(np.min(chunk)))
        clipped_samples += int(np.count_nonzero(np.abs(chunk) >= 1.0))
        chunk64 = chunk.astype(np.float64)
        square_sum += float(np.sum(chunk64 * chunk64))
    rms = float(np.sqrt(square_sum / float(decoded.size)))
    clipped_pct = float(clipped_samples / float(decoded.size) * 100.0)
    true_peak = _estimate_true_peak(decoded)
    return {
        "rms_db": float(20.0 * np.log10(rms + 1e-12)),
        "sample_peak_dbfs": float(20.0 * np.log10(sample_peak + 1e-12)),
        "true_peak_dbtp": float(20.0 * np.log10(true_peak + 1e-12)),
        "clipped_sample_pct": clipped_pct,
        "duration_sec": float(len(decoded) / float(sr)),
    }


def _audio_quality_metrics(audio: np.ndarray, sr: int) -> Dict[str, float]:
    """Compact, stage-local level and clipping measurements for synthesis diagnostics."""
    x = np.asarray(audio, dtype=np.float32)
    non_finite_count = 0
    near_full_scale = 0
    square_sum = 0.0
    block_samples = max(1, int(sr) * 5)
    for start in range(0, len(x), block_samples):
        block = x[start : start + block_samples]
        non_finite_count += int(np.count_nonzero(~np.isfinite(block)))
        safe_block = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
        near_full_scale += int(np.count_nonzero((safe_block >= 0.999) | (safe_block <= -0.999)))
        block64 = safe_block.astype(np.float64)
        square_sum += float(np.sum(block64 * block64))
    x = np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 1:
        x = x[:, None]
    if x.size == 0:
        return {
            "duration_sec": 0.0,
            "rms_db": -120.0,
            "active_rms_db": -120.0,
            "sample_peak_dbfs": -120.0,
            "near_full_scale_pct": 0.0,
            "non_finite_samples": float(non_finite_count),
        }

    peak = max(float(np.max(x)), -float(np.min(x)))
    rms = float(np.sqrt(square_sum / float(x.size)))
    hop = max(1, int(sr) // 100)
    n_frames = len(x) // hop
    if n_frames:
        frame_rms_parts: List[np.ndarray] = []
        frame_block = max(1, int(sr) * 5 // hop)
        for start_fr in range(0, n_frames, frame_block):
            end_fr = min(n_frames, start_fr + frame_block)
            frames = x[start_fr * hop : end_fr * hop].reshape(end_fr - start_fr, hop, x.shape[1])
            frame_rms_parts.append(np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=(1, 2))))
        frame_rms = np.concatenate(frame_rms_parts)
        p50 = float(np.percentile(frame_rms, 50))
        active = frame_rms[frame_rms >= max(1e-6, p50 * 0.65)]
        active_rms = float(np.sqrt(np.mean(np.square(active, dtype=np.float64)))) if len(active) else rms
    else:
        active_rms = rms
    return {
        "duration_sec": float(len(x) / float(sr)),
        "rms_db": float(20.0 * np.log10(rms + 1e-12)),
        "active_rms_db": float(20.0 * np.log10(active_rms + 1e-12)),
        "sample_peak_dbfs": float(20.0 * np.log10(peak + 1e-12)),
        "near_full_scale_pct": float(near_full_scale / float(x.size) * 100.0),
        "non_finite_samples": float(non_finite_count),
    }


def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    if overlap <= 0:
        return chunk2.copy()
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    fade_in = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    out = chunk2.copy()
    n = min(len(out), overlap, len(chunk1))
    out[:n] = out[:n] * fade_in[:n] + chunk1[-n:] * fade_out[:n]
    return out


def _normalize_for_analysis(audio: np.ndarray) -> np.ndarray:
    """自适应预归一化（99.5 分位对齐至 0.50），兼容 -48 dB 手机轻录至 0 dBFS 强录。"""
    x = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p995 = float(np.percentile(np.abs(x), 99.5)) if len(x) > 0 else 0.0
    if p995 < 1e-6:
        return x
    scale = min(100.0, 0.50 / p995)
    return np.clip(x * scale, -1.0, 1.0).astype(np.float32)


def _normalize_active_rms(
    audio: np.ndarray,
    sr: int,
    target_dbfs: float = -18.0,
    knee: float = 0.72,
    ceil: float = 0.86,
) -> np.ndarray:
    """将有效发声帧（非静音段）精准对齐至目标 RMS（默认 -18 dBFS），仅对偶发瞬态峰值软限幅。"""
    x = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if len(x) < max(64, sr // 20):
        return x
    hop = max(1, sr // 100)
    n_fr = max(1, len(x) // hop)
    fr_rms = np.sqrt(np.mean(x[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    p50 = float(np.percentile(fr_rms, 50))
    act = fr_rms[fr_rms >= max(1e-6, p50 * 0.65)]
    cur_rms = float(np.sqrt(np.mean(act ** 2))) if len(act) > 0 else float(np.sqrt(np.mean(x ** 2)))
    if cur_rms < 1e-6:
        return x
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    gain = float(np.clip(target_lin / cur_rms, 0.05, 120.0))
    y = _soft_limit(x * gain, knee=knee, ceil=ceil)

    # 微调复核一次，防止瞬态峰值压限造成有效响度偏移
    fr_rms2 = np.sqrt(np.mean(y[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    act2 = fr_rms2[fr_rms2 >= max(1e-6, float(np.percentile(fr_rms2, 50)) * 0.65)]
    cur_rms2 = float(np.sqrt(np.mean(act2 ** 2))) if len(act2) > 0 else float(np.sqrt(np.mean(y ** 2)))
    if cur_rms2 > 1e-6:
        trim = float(np.clip(target_lin / cur_rms2, 0.80, 1.25))
        y = _soft_limit(y * trim, knee=min(0.82, knee + 0.02), ceil=min(0.90, ceil + 0.02))
    return y.astype(np.float32)


def _frame_harmonicity_and_f0_fast(
    audio: np.ndarray,
    sr: int,
    hop_ms: float = 40.0,
    win_ms: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    向量化批量 FFT 归一化自相关周期度（HNR）与基频估计（75~520 Hz），5 分钟音频仅耗时 ~0.4s。
    用于：1) 区分真实歌唱（持续稳音）vs 平调朗读；2) 精准剔除吸气、吸鼻涕、喷麦等非谐波杂音。
    """
    decim = max(1, int(sr) // 11025)
    x = np.ascontiguousarray(audio[::decim], dtype=np.float32)
    fs = float(sr) / float(decim)
    win = max(64, int(fs * win_ms / 1000.0))
    hop = max(32, int(fs * hop_ms / 1000.0))
    min_lag = max(2, int(fs / 520.0))
    max_lag = min(win - 2, int(fs / 75.0))
    if len(x) < win or max_lag <= min_lag:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    n_fr = (len(x) - win) // hop + 1
    idx = np.arange(n_fr)[:, None] * hop + np.arange(win)[None, :]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sum(frames * frames, axis=1)
    rms = np.sqrt(energy / float(win)).astype(np.float32)

    fft_len = 1 << int(np.ceil(np.log2(win * 2)))
    spec = np.fft.rfft(frames, n=fft_len, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_len, axis=1)[:, : max_lag + 1]
    denom = np.maximum(acf[:, 0:1], 1e-12)
    r = acf[:, min_lag : max_lag + 1] / denom
    pk_idx = np.argmax(r, axis=1)
    r_pk = r[np.arange(n_fr), pk_idx]
    valid = energy >= 1e-8
    hnr = np.where(valid, np.maximum(0.0, r_pk), 0.0).astype(np.float32)
    f0 = np.where(valid & (r_pk >= 0.48), fs / (min_lag + pk_idx), 0.0).astype(np.float32)
    return hnr, f0, rms


def select_best_reference_window_with_meta(
    audio_44k: np.ndarray,
    sr: int = 44100,
    window_sec: float = 24.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    歌唱感知参考干声窗口优选器（全电平自适应，绝不误选末尾朗读、吸鼻涕或挤嗓喊叫段落）：
      1) 优先匹配高持续音占比（sustained >= 240ms）、高谐波度（HNR）、自然歌唱音域（155~390Hz）
         与良好旋律跨度的真实歌唱窗口；
      2) 奖励温润胸声（120~420Hz）+ 清晰歌唱共振峰（2.2k~5kHz），温和抑制过闷近讲轰鸣（chest>65%），
         重罚挤嗓/鸭叫中频堆积（450~1100Hz > 44%）、削波与脉冲峰均比异常；
      3) 若用户样本全部为朗读无歌唱，自动平滑回退为最干净、最温润、无削波的朗读窗口。
    """
    win_len = int(sr * window_sec)
    if len(audio_44k) <= 0:
        return audio_44k.astype(np.float32), {"start_sec": 0.0, "mode": "empty"}
    candidate_len = min(win_len, len(audio_44k))

    from scipy.signal import butter, sosfiltfilt

    norm = _normalize_for_analysis(audio_44k)
    sos_hp = butter(4, 75.0, btype="highpass", fs=sr, output="sos")
    norm_hp = sosfiltfilt(sos_hp, norm.astype(np.float64)).astype(np.float32)

    hnr_all, f0_all, rms_all = _frame_harmonicity_and_f0_fast(norm_hp, sr, hop_ms=40.0, win_ms=50.0)
    fr_per_sec = 25.0  # 40ms hop
    active_thr = max(0.012, float(np.percentile(rms_all, 75)) * 0.22) if len(rms_all) else 0.015

    hop = int(sr * 2.0)
    best_score = -1e9
    best_start = 0
    best_info: Dict[str, Any] = {"start_sec": 0.0, "mode": "fallback"}

    for start in range(0, len(audio_44k) - candidate_len + 1, hop):
        seg_raw = audio_44k[start : start + candidate_len]
        seg = norm_hp[start : start + candidate_len]
        if float(np.max(np.abs(seg))) < 0.02:
            continue

        f_st = int(round((start / float(sr)) * fr_per_sec))
        f_ed = min(len(hnr_all), int(round(((start + candidate_len) / float(sr)) * fr_per_sec)))
        if f_ed - f_st < 25:
            continue

        h_w = hnr_all[f_st:f_ed]
        f0_w = f0_all[f_st:f_ed]
        r_w = rms_all[f_st:f_ed]

        active = r_w > active_thr
        active_ratio = float(np.mean(active))
        if active_ratio < 0.22:
            continue

        voiced = active & (h_w >= 0.50) & (f0_w >= 75.0)
        voiced_ratio = float(np.mean(voiced))

        # 持续稳音占比（歌唱核心声学指纹：连续 >=240ms 平滑音高段）
        sustained = 0
        run = 0
        prev_f0 = 0.0
        for v_flag, f_val in zip(voiced, f0_w):
            if v_flag:
                if prev_f0 > 0.0 and abs(12.0 * np.log2(float(f_val) / prev_f0)) <= 1.8:
                    run += 1
                else:
                    if run >= 6:
                        sustained += run
                    run = 1
                prev_f0 = float(f_val)
            else:
                if run >= 6:
                    sustained += run
                run = 0
                prev_f0 = 0.0
        if run >= 6:
            sustained += run
        sustained_ratio = sustained / float(max(1, int(np.sum(active))))
        mean_hnr = float(np.mean(h_w[voiced])) if np.any(voiced) else 0.0

        vf0 = f0_w[voiced]
        if len(vf0) >= 8:
            f0_med = float(np.median(vf0))
            f0_span_st = float(
                12.0 * np.log2((float(np.percentile(vf0, 90)) + 1e-6) / (float(np.percentile(vf0, 10)) + 1e-6))
            )
        else:
            f0_med = 0.0
            f0_span_st = 0.0

        # 奖励自然开放的歌唱音域（160~390Hz，比 120Hz 平调朗读更贴近流行演唱共振）
        if 175.0 <= f0_med <= 380.0:
            pitch_reg_bonus = 0.45
        elif 145.0 <= f0_med < 175.0:
            pitch_reg_bonus = 0.22
        else:
            pitch_reg_bonus = 0.0
        melody_span_bonus = min(0.45, max(0.0, (f0_span_st - 3.5) / 10.0) * 0.45)

        # 频谱健康度（胸腔暖度 + 歌手共振峰清晰度 - 近讲过闷轰鸣 - 挤嗓鸭叫中频）
        sub = seg[::2]
        spec = np.abs(np.fft.rfft(sub * np.hanning(len(sub)))) ** 2
        freqs = np.fft.rfftfreq(len(sub), 2.0 / sr)
        tot = float(np.sum(spec[freqs >= 80.0])) + 1e-12
        chest = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 420.0)])) / tot
        honk = float(np.sum(spec[(freqs >= 450.0) & (freqs <= 1100.0)])) / tot
        clar = float(np.sum(spec[(freqs >= 2200.0) & (freqs <= 5000.0)])) / tot

        clip_ratio = float(np.mean(np.abs(seg_raw) > 0.96))
        seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-8
        crest_db = float(20.0 * np.log10((float(np.max(np.abs(seg))) + 1e-8) / seg_rms))
        crest_pen = max(0.0, crest_db - 15.0) * 0.08

        chest_bonus = min(chest, 0.50) * 1.3
        boom_pen = max(0.0, chest - 0.66) * 1.4  # 轻微惩罚过闷近讲低频堆积
        honk_pen = max(0.0, honk - 0.44) * 3.8   # 严惩挤嗓/鸭叫中频堆积
        clar_bonus = min(clar, 0.12) * 4.5       # 奖励自然清晰的歌手共振峰

        score = (
            active_ratio * 1.2
            + voiced_ratio * 1.2
            + sustained_ratio * 2.6
            + mean_hnr * 1.2
            + pitch_reg_bonus
            + melody_span_bonus
            + chest_bonus
            + clar_bonus
            - boom_pen
            - honk_pen
            - clip_ratio * 12.0
            - crest_pen
        )
        if score > best_score:
            best_score = score
            best_start = start
            best_info = {
                "start_sec": round(start / float(sr), 1),
                "score": round(float(score), 3),
                "sustained": round(float(sustained_ratio), 3),
                "hnr": round(float(mean_hnr), 3),
                "f0_med": round(float(f0_med), 1),
                "f0_span_st": round(float(f0_span_st), 1),
                "chest_pct": round(float(chest * 100.0), 1),
                "honk_pct": round(float(honk * 100.0), 1),
                "clar_pct": round(float(clar * 100.0), 1),
                "mode": "singing" if sustained_ratio >= 0.40 else "speech",
            }

    return audio_44k[best_start : best_start + candidate_len].astype(np.float32), best_info


def select_best_reference_window(audio_44k: np.ndarray, sr: int = 44100, window_sec: float = 24.0) -> np.ndarray:
    """对外保持纯数组返回签名兼容。"""
    seg, _ = select_best_reference_window_with_meta(audio_44k, sr=sr, window_sec=window_sec)
    return seg


def prepare_clean_user_reference(
    ref_audio_path: Path,
    out_wav_path: Path,
    repo_root: Path,
    auto_clean_ref: bool = True,
    ref_dereverb: bool = True,
    target_sec: float = 16.0,
    sr: int = 44100,
) -> Dict[str, Any]:
    """
    录音棚级用户参考声纹清洗器：
      1) 歌唱感知全段优选 24s 最佳真实歌唱窗口（防误选末尾朗读 / 挤嗓 / 削波段）；
      2) 可选 Mel-Band-RoFormer 混合去混响（72% 湿 + 28% 干），消除房间回声同时保留自然胸声厚度；
      3) 仅做 75Hz 柔和高通清理次低频，绝不对 mel2 做破坏性二次 EQ 挖坑/拔尖；
      4) 谐波门控精准剔除吸气、吸鼻涕、喷麦等非谐波杂音，按完整乐句拼接至 14~18s（绝不拦腰截断尾字）；
      5) 有效发声帧精准对齐至 -18.0 dBFS RMS + 透明软限幅（杜绝 -26 dB 欠驱动问题）。
    """
    import librosa
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    ref_load_diagnostics: Dict[str, Any] = {}
    raw = _load_audio_mono(ref_audio_path, sr, repo_root, diagnostics=ref_load_diagnostics)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    seg, sel_info = select_best_reference_window_with_meta(raw, sr=sr, window_sec=24.0)

    # 先将选出段落归一化至健康分析电平，确保 RoFormer 去混响与静音切分对 -48dB 轻录同样精准
    seg = _normalize_for_analysis(seg)

    dereverb_applied = False
    if auto_clean_ref and ref_dereverb:
        try:
            from compute_agent.roformer_separator import check_roformer_models_status, run_single_roformer_dereverb

            rf_status = check_roformer_models_status(repo_root)
            if rf_status.get("files_ready"):
                dry_copy = seg.copy()
                derev = run_single_roformer_dereverb(seg, sr=sr, repo_root=repo_root, mode="less_aggressive")
                if len(derev) == len(dry_copy):
                    # 72% 温和去混响 + 28% 原声谐波厚度：去房间盒味同时保持人声圆润不发干
                    seg = (0.72 * derev + 0.28 * dry_copy).astype(np.float32)
                else:
                    seg = derev.astype(np.float32)
                dereverb_applied = True
        except Exception:
            dereverb_applied = False

    if auto_clean_ref:
        # 仅保留 75Hz 干净次低频高通，完整忠实保留用户真实声道泛音给 Seed-VC mel2
        sos_hp = butter(4, 75.0, btype="highpass", fs=sr, output="sos")
        seg = sosfiltfilt(sos_hp, seg.astype(np.float64)).astype(np.float32)

    intervals = librosa.effects.split(seg, top_db=28, frame_length=2048, hop_length=512)
    pieces: List[np.ndarray] = []
    fade = int(sr * 0.020)
    pad = int(sr * 0.060)
    gap = np.zeros(int(sr * 0.040), dtype=np.float32)
    min_target_samples = int(sr * max(8.0, target_sec - 2.0))
    max_hard_samples = int(sr * min(20.0, target_sec + 2.5))
    total = 0
    dropped_nonharmonic = 0

    for st, ed in intervals:
        s0 = max(0, int(st) - pad)
        e0 = min(len(seg), int(ed) + pad)
        if e0 - s0 < int(sr * 0.22):
            dropped_nonharmonic += 1
            continue
        chunk = seg[s0:e0].copy()

        # 谐波门控：自动剔除孤立吸气声、吸鼻涕、喷麦、唇齿杂音
        h_c, _, _ = _frame_harmonicity_and_f0_fast(chunk, sr, hop_ms=30.0, win_ms=40.0)
        if len(h_c) > 0:
            p80_hnr = float(np.percentile(h_c, 80))
            voiced_frac = float(np.mean(h_c >= 0.50))
            if p80_hnr < 0.48 or (len(chunk) < int(sr * 0.85) and voiced_frac < 0.25):
                dropped_nonharmonic += 1
                continue

        # 完整乐句收尾：若已达到 min_target 且追加本句会超上限，则在上一句末尾自然收尾（绝不截断字尾）
        if total >= min_target_samples and (total + len(gap) + len(chunk)) > max_hard_samples:
            break

        if len(chunk) > 2 * fade:
            t_f = np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)
            chunk[:fade] *= np.sin(t_f) ** 2
            chunk[-fade:] *= np.cos(t_f) ** 2

        if pieces:
            pieces.append(gap)
            total += len(gap)
        pieces.append(chunk)
        total += len(chunk)
        if total >= int(sr * target_sec):
            break

    clean = np.concatenate(pieces) if pieces else seg
    if len(clean) > max_hard_samples:
        clean = clean[:max_hard_samples].copy()
        if len(clean) > fade:
            clean[-fade:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)) ** 2
    elif len(clean) < int(sr * 3.0):
        clean = seg[: min(len(seg), int(sr * target_sec))].copy()

    # 有效发声帧精准对齐至 -18.0 dBFS RMS（透明软限幅仅抑制孤立瞬态尖峰）
    clean = _normalize_active_rms(clean, sr=sr, target_dbfs=-18.0, knee=0.72, ceil=0.86)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), clean.astype(np.float32), sr, subtype="PCM_16")
    clean_metrics = _audio_quality_metrics(clean, sr)
    return {
        "duration_sec": round(len(clean) / float(sr), 2),
        "rms_db": round(clean_metrics["rms_db"], 2),
        "active_rms_db": round(clean_metrics["active_rms_db"], 2),
        "sample_peak_dbfs": round(clean_metrics["sample_peak_dbfs"], 2),
        "near_full_scale_pct": round(clean_metrics["near_full_scale_pct"], 6),
        "audio_metrics": clean_metrics,
        "input_non_finite_samples": int(ref_load_diagnostics.get("non_finite_samples", 0)),
        "dereverb_applied": dereverb_applied,
        "auto_clean_ref": bool(auto_clean_ref),
        "dropped_nonharmonic": dropped_nonharmonic,
        "selection": sel_info,
    }


def sanitize_singing_f0(
    f0: np.ndarray,
    rms_100: np.ndarray,
    stabilize_jitter: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    外科级歌唱 F0 净化与长音稳音器（紧接在 repair_raspy_vowel_f0_dropouts 之后运行）：
      1) 消除句尾/句首极低能量气声上的 RMVPE 假八度尖叫（rms < 12% 歌唱中位能量 且 突跳 >= 4.5 半音）；
      2) 消除持续发声中孤立 1~3 帧沙哑次谐波/八度跳变毛刺（> 4.5 半音偏离局部 9 帧中值），
         以对数线性插值平滑修复；
      3) 自适应长音高频微抖稳定器（Pass 3）：仅在检测到高于 8.5 Hz 的高频细碎微抖（二阶差分 > 0.06 半音）
         处按抖动强度柔和混合 8.5 Hz 零相位平滑轮廓（单帧最大修正 <= 0.85 半音），
         100% 原样保留 4.5~7.0 Hz 真人自然颤音与转音，彻底消除长音发抖、发虚与电音颤感。
    """
    out = f0.astype(np.float32).copy()
    n = len(out)
    stats = {"tail_glitches_zeroed": 0, "spike_frames_repaired": 0, "jitter_frames_stabilized": 0}
    if n < 10 or len(rms_100) < n:
        return out, stats

    r = rms_100[:n].astype(np.float32)
    voiced_r = r[out > 1.0]
    if len(voiced_r) < 10:
        return out, stats
    weak_thr = float(np.median(voiced_r)) * 0.12

    # Pass 1: 抑制低能量气声尾音/起音假八度尖叫
    i = 0
    while i < n:
        if out[i] <= 1.0:
            i += 1
            continue
        j = i
        while j < n and out[j] > 1.0:
            j += 1
        if j - i >= 6:
            strong_idx = [k for k in range(i, j) if r[k] >= weak_thr]
            if strong_idx:
                last_s = strong_idx[-1]
                anchor_end = float(np.median(out[max(i, last_s - 4) : last_s + 1]))
                for k in range(last_s + 1, j):
                    if abs(12.0 * np.log2(float(out[k]) / max(anchor_end, 1.0))) >= 4.5:
                        out[k:j] = 0.0
                        stats["tail_glitches_zeroed"] += j - k
                        break
                first_s = strong_idx[0]
                if first_s > i:
                    anchor_st = float(np.median(out[first_s : min(j, first_s + 5)]))
                    for k in range(first_s - 1, i - 1, -1):
                        if abs(12.0 * np.log2(float(out[k]) / max(anchor_st, 1.0))) >= 4.5:
                            out[i : k + 1] = 0.0
                            stats["tail_glitches_zeroed"] += k + 1 - i
                            break
        i = j

    # Pass 2: 修复持续发声中孤立 1~3 帧次谐波/八度毛刺
    i = 0
    while i < n:
        if out[i] <= 1.0:
            i += 1
            continue
        j = i
        while j < n and out[j] > 1.0:
            j += 1
        if j - i >= 7:
            log_seg = np.log2(out[i:j].astype(np.float64))
            med = np.empty_like(log_seg)
            seg_len = len(log_seg)
            for k in range(seg_len):
                med[k] = np.median(log_seg[max(0, k - 4) : min(seg_len, k + 5)])
            bad = np.abs(log_seg - med) * 12.0 > 4.5
            k = 0
            while k < seg_len:
                if not bad[k]:
                    k += 1
                    continue
                m = k
                while m < seg_len and bad[m]:
                    m += 1
                if (m - k) <= 3 and k > 0 and m < seg_len:
                    left_v = log_seg[k - 1]
                    right_v = log_seg[m]
                    span = float(m - (k - 1))
                    for t_idx in range(k, m):
                        frac = (t_idx - (k - 1)) / span
                        out[i + t_idx] = float(2.0 ** (left_v + frac * (right_v - left_v)))
                    stats["spike_frames_repaired"] += m - k
                k = m
        i = j

    # Pass 3: 自适应长音高频微抖稳定器（只抚平 >8.5Hz RMVPE 细碎微抖，零伤 4.5~7Hz 自然颤音）
    if stabilize_jitter:
        from scipy.signal import butter, sosfiltfilt

        sos_lp = butter(3, 8.5, btype="lowpass", fs=100.0, output="sos")
        i = 0
        while i < n:
            if out[i] <= 1.0:
                i += 1
                continue
            j = i
            while j < n and out[j] > 1.0:
                j += 1
            seg_len = j - i
            if seg_len >= 14:
                st = 12.0 * np.log2(out[i:j].astype(np.float64))
                # 二阶差分衡量局部高频毛刺抖动（干净 5.5Hz 自然颤音 d2 <= 0.03 半音；微抖 >= 0.08 半音）
                d2 = np.zeros(seg_len, dtype=np.float64)
                d2[1:-1] = np.abs(st[1:-1] - 0.5 * (st[:-2] + st[2:]))
                # 9 帧（90ms）局部抖动包络
                ker = np.ones(9, dtype=np.float64) / 9.0
                jitter_env = np.convolve(d2, ker, mode="same")
                weights = np.clip((jitter_env - 0.06) / 0.14, 0.0, 1.0)
                if np.any(weights > 1e-3):
                    st_smooth = sosfiltfilt(sos_lp, st)
                    delta = np.clip(st_smooth - st, -0.85, 0.85)
                    st_fixed = st + weights * delta
                    out[i:j] = (2.0 ** (st_fixed / 12.0)).astype(np.float32)
                    stats["jitter_frames_stabilized"] += int(np.count_nonzero(weights > 0.05))
            i = j

    return out, stats


def compute_smart_octave_shift(
    f0_src_hz: np.ndarray,
    f0_ref_hz: np.ndarray,
    threshold_semitones: float = 8.5,
    min_src_median_for_down_hz: float = 265.0,
    max_src_median_for_up_hz: float = 220.0,
    min_shifted_p10_hz: float = 85.0,
    max_shifted_p90_hz: float = 620.0,
    min_ref_p10_ratio_for_down: float = 0.72,
) -> Tuple[int, Dict[str, Any]]:
    """
    跨性别 / 跨音域智能整八度同调适配（±12 半音，严格保持与原版伴奏 100% 同调）：
      - 当原唱基频中位数比用户参考声纹高 >= 8.5 半音（如男声唱女高音《走西口》差 +19 半音），
        且原唱本身处于女声/高音区（>= 265 Hz）、降八度后低音段仍安全高于 85 Hz 且不低于用户
        底音的 72% 时，自动施加精确 -12 半音（降整八度），彻底消除变调、挤嗓与胸腔缺失；
      - 当原唱基频中位数比用户参考声纹低 <= -8.5 半音（如女声唱男低音），且原唱处于男低音区
        （<= 220 Hz）、升八度后高音段不高于 620 Hz 时，自动施加精确 +12 半音（升整八度）；
      - 同性别或音域兼容的曲目保持 0 半音，不做任何干预。
    """
    v_src = np.asarray(f0_src_hz, dtype=np.float64)
    v_ref = np.asarray(f0_ref_hz, dtype=np.float64)
    v_src = v_src[np.isfinite(v_src) & (v_src > 1.0)]
    v_ref = v_ref[np.isfinite(v_ref) & (v_ref > 1.0)]

    info: Dict[str, Any] = {
        "applied": False,
        "shift_semitones": 0,
        "gap_semitones": 0.0,
        "src_f0_p10_hz": 0.0,
        "src_f0_median_hz": 0.0,
        "src_f0_p90_hz": 0.0,
        "ref_f0_p10_hz": 0.0,
        "ref_f0_median_hz": 0.0,
        "ref_f0_p90_hz": 0.0,
        "reason": "insufficient_voiced_frames",
    }
    if len(v_src) < 15 or len(v_ref) < 15:
        return 0, info

    src_p10, src_med, src_p90 = [float(x) for x in np.percentile(v_src, [10, 50, 90])]
    ref_p10, ref_med, ref_p90 = [float(x) for x in np.percentile(v_ref, [10, 50, 90])]
    gap_st = float(12.0 * np.log2(src_med / max(ref_med, 1.0)))

    info.update(
        {
            "gap_semitones": round(gap_st, 2),
            "src_f0_p10_hz": round(src_p10, 2),
            "src_f0_median_hz": round(src_med, 2),
            "src_f0_p90_hz": round(src_p90, 2),
            "ref_f0_p10_hz": round(ref_p10, 2),
            "ref_f0_median_hz": round(ref_med, 2),
            "ref_f0_p90_hz": round(ref_p90, 2),
        }
    )

    # Case 1: 男声唱女高音 -> 精确降一个八度 (-12 st)
    if gap_st >= threshold_semitones and src_med >= min_src_median_for_down_hz:
        shifted_p10 = src_p10 * 0.5
        safe_floor = max(min_shifted_p10_hz, ref_p10 * min_ref_p10_ratio_for_down)
        if shifted_p10 >= safe_floor and abs(gap_st - 12.0) < abs(gap_st) - 1.5:
            info["applied"] = True
            info["shift_semitones"] = -12
            info["reason"] = "cross_register_octave_down"
            return -12, info
        info["reason"] = "octave_down_blocked_by_low_floor"
        return 0, info

    # Case 2: 女声唱男低音 -> 精确升一个八度 (+12 st)
    if gap_st <= -threshold_semitones and src_med <= max_src_median_for_up_hz:
        shifted_p90 = src_p90 * 2.0
        if shifted_p90 <= max_shifted_p90_hz and abs(gap_st + 12.0) < abs(gap_st) - 1.5:
            info["applied"] = True
            info["shift_semitones"] = 12
            info["reason"] = "cross_register_octave_up"
            return 12, info
        info["reason"] = "octave_up_blocked_by_high_ceiling"
        return 0, info

    info["reason"] = "within_compatible_register"
    return 0, info


def _plan_silence_aware_chunks(
    total_frames: int,
    max_chunk_frames: int,
    overlap_frames: int,
    ref_rms_frames: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """
    静音感知乐句边界分块规划器：
    返回 [(chunk_start, chunk_end, keep_start_in_chunk, keep_end_in_chunk), ...]，
    使每一段的保留区间 [cut_prev, cut_next) 严格无重叠、无缝覆盖 [0, total_frames)，
    且所有切分点均落在乐句间静音谷底（绝不在歌词中途硬切），同时向左右提供完整重叠上下文。
    """
    if total_frames <= max_chunk_frames:
        return [(0, total_frames, 0, total_frames)]

    half_ov = max(8, overlap_frames // 2)
    effective_max = max(64, max_chunk_frames - overlap_frames)
    min_step = max(32, int(effective_max * 0.55))
    max_step = max(min_step + 1, int(effective_max * 0.95))

    cuts = [0]
    pos = 0
    n_rms = len(ref_rms_frames)
    while total_frames - pos > effective_max:
        lo = min(total_frames - 1, pos + min_step)
        hi = min(total_frames - 1, pos + max_step)
        if lo >= hi:
            cut = min(total_frames, pos + effective_max)
        else:
            # 在 [lo, hi] 区间寻找能量最低的乐句间静音点（5 帧平滑，避免误命中单帧过零）
            r_lo = min(n_rms - 1, lo)
            r_hi = min(n_rms, hi + 1)
            if r_hi > r_lo:
                win_rms = ref_rms_frames[r_lo:r_hi]
                if len(win_rms) >= 5:
                    kernel = np.ones(5, dtype=np.float32) / 5.0
                    sm = np.convolve(win_rms, kernel, mode="same")
                else:
                    sm = win_rms
                best_rel = int(np.argmin(sm))
                cut = lo + best_rel
            else:
                cut = hi
        if cut <= pos:
            cut = min(total_frames, pos + effective_max)
        cuts.append(cut)
        pos = cut
    cuts.append(total_frames)

    plan: List[Tuple[int, int, int, int]] = []
    for idx in range(len(cuts) - 1):
        seg_st = cuts[idx]
        seg_ed = cuts[idx + 1]
        c_st = max(0, seg_st - half_ov)
        c_ed = min(total_frames, seg_ed + half_ov)
        # 确保单块长度绝对不超过 max_chunk_frames（RoPE/cache 上限安全）
        if c_ed - c_st > max_chunk_frames:
            excess = (c_ed - c_st) - max_chunk_frames
            left_trim = min(seg_st - c_st, excess // 2)
            c_st += left_trim
            c_ed = min(c_ed, c_st + max_chunk_frames)
        plan.append((c_st, c_ed, seg_st - c_st, seg_ed - c_st))
    return plan


def apply_studio_vocal_chain(
    vocal_48k_mono: np.ndarray,
    src_dry_48k_mono: np.ndarray,
    sr: int = 48000,
    reverb_wet: float = 0.0,
    f0_100: Optional[np.ndarray] = None,
    enhance_tone: bool = True,
) -> np.ndarray:
    """
    录音棚级离线母带人声链（Studio v2.1），输出 48kHz 立体声 float32：
      1) 原唱 RMS + F0 双判据智能静音门限（彻底清净前奏/间奏伴奏漏音，80ms 前瞻 + 140ms 保持 + 420ms 柔和淡出，
         100% 保护字头气口与句尾长拖音）；
      2) 音乐化温润 EQ（80Hz HPF / +0.9dB@185Hz 胸腔厚度 / -0.8dB@310Hz 清闷糊 / -1.5dB@13.5kHz 柔和去数码毛刺）；
      3) 动态中高频金属刺耳驯服（2.8~4.6kHz，最大 -2.4 dB，减少 BigVGAN 机械感/金属管味）+ 分频动态去齿音（6.2~9.5kHz）；
      4) 微量 Class-A 模拟话放偶次谐波暖色润色（4.5% 混合，消除冷硬数码味，提升人声立体听感）；
      5) 轻度 Soft-Knee 光学人声压限（-20dB, 1.6:1, 6dB 软拐点, +0.5dB makeup）；
      6) 相对响度 1:1 对齐原唱干声（-13.5 dBFS 有效响度封顶 + -1.0 dBFS 软限幅），默认输出纯干中心立体声。
    """
    from scipy.signal import butter, sosfiltfilt

    n = min(len(vocal_48k_mono), len(src_dry_48k_mono))
    if n <= 0:
        return np.zeros((sr, 2), dtype=np.float32)

    v = vocal_48k_mono[:n].astype(np.float32)
    ref = src_dry_48k_mono[:n].astype(np.float32)

    # 1. 原唱 RMS + F0 双判据智能静音门限（清净前奏/间奏杂音，绝不切字头与长拖音）
    hop = max(1, sr // 100)  # 10ms
    n_fr = max(1, n // hop)
    ref_rms = np.sqrt(np.mean(ref[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    p90_ref = float(np.percentile(ref_rms, 90)) if len(ref_rms) else 0.05
    act_thr = max(1e-4, p90_ref * 0.25)
    act_mask = ref_rms >= act_thr
    ref_act_med = float(np.median(ref_rms[act_mask])) if int(np.count_nonzero(act_mask)) > 10 else max(0.02, p90_ref)

    g_full, _ = _build_source_vocal_gate(
        ref,
        sr=sr,
        f0_100=f0_100,
        lookahead_ms=80.0,
        hold_ms=140.0,
        release_ms=420.0,
        floor_gain=0.0,
    )
    v = (v * g_full).astype(np.float32)

    # 2. 音乐化温润 EQ（去低频嗡声 + 温暖胸腔厚度 + 清闷糊 + 柔化超高频数码毛刺）
    sos_hp = butter(4, 80.0, btype="highpass", fs=sr, output="sos")
    v = sosfiltfilt(sos_hp, v.astype(np.float64)).astype(np.float32)
    if enhance_tone:
        v = _peaking_eq(v, sr, 185.0, 0.9, 0.85)
        v = _peaking_eq(v, sr, 310.0, -0.8, 1.1)
        v = _high_shelf_eq(v, sr, 13500.0, -1.5, S=0.7)
    else:
        v = _peaking_eq(v, sr, 250.0, -0.8, 1.0)

    # 3. 动态中高频金属刺耳驯服 + 分频动态去齿音 + 微量模拟话放暖色 + Soft-Knee 平稳压限
    if enhance_tone:
        v = _dynamic_harshness_tamer(v, sr, low_hz=2800.0, high_hz=4600.0, max_reduce_db=2.4)
    v = _dynamic_deesser(v, sr, low_hz=6200.0, high_hz=9500.0, max_reduce_db=3.0)
    if enhance_tone:
        v = _subtle_analog_warmth(v, sr, drive=1.4, wet=0.18)
    v = _soft_compressor(v, sr, thresh_db=-20.0, ratio=1.6, makeup_db=0.5, knee_db=6.0)

    # 4. 相对原唱干声精确响度对齐（带安全动态上限，防高响度曲目削波发脆）
    if int(np.count_nonzero(act_mask)) > 15:
        v_rms_fr = np.sqrt(np.mean(v[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
        cur_rms = float(np.median(v_rms_fr[act_mask])) + 1e-6
        # 严格贴合原唱干声与伴奏的比例，同时封顶在 -13.5 dBFS（0.211）避免顶死限幅器
        max_safe_active_rms = 10.0 ** (-13.5 / 20.0)
        target_rms = min(ref_act_med, max_safe_active_rms)
        gain = float(np.clip(target_rms / cur_rms, 0.35, 2.8))
        v = (v * gain).astype(np.float32)

    # 5. 干净立体声 Plate 混响 + 透明宽余量软限幅
    v_stereo = _studio_plate_reverb(
        v, sr, wet=max(0.0, min(0.25, float(reverb_wet))), decay_sec=1.05, predelay_ms=24.0
    )

    if len(v_stereo) < len(src_dry_48k_mono):
        pad_len = len(src_dry_48k_mono) - len(v_stereo)
        v_stereo = np.vstack([v_stereo, np.zeros((pad_len, 2), dtype=np.float32)])
    return _soft_limit(v_stereo, knee=0.78, ceil=0.89)


def run_seedvc_synthesis(
    dry_vocal_path: Path,
    ref_vocal_path: Path,
    out_dir: Path,
    repo_root: Path,
    config: Optional[Dict[str, Any]] = None,
    ft_checkpoint_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[str, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    执行完整 Seed-VC Studio v2 离线合成任务并产出 baked_vocal.mp3 + clean_ref.wav + meta.json。
    """
    warnings.filterwarnings("ignore")
    t_start = time.perf_counter()
    cfg = dict(config or {})
    root = Path(repo_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    status = check_seedvc_models_status(root)
    if not status["ready"]:
        raise RuntimeError(
            "Seed-VC 模型或依赖未就绪，缺失项: "
            + ", ".join(status["missing"] + status["missing_deps"])
        )

    repo_dir = Path(status["repo_dir"])
    models_dir = Path(status["models_dir"])
    rmvpe_path = Path(status["rmvpe_path"])

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    diffusion_steps = max(15, min(60, int(cfg.get("seedvcDiffusionSteps", cfg.get("diffusion_steps", 45)))))
    cfg_rate = max(0.0, min(1.0, float(cfg.get("seedvcCfgRate", cfg.get("cfg_rate", 0.65)))))
    requested_semi_shift = max(-12, min(12, int(cfg.get("seedvcPitchShift", cfg.get("pitch_shift", 0)))))
    semi_shift = requested_semi_shift
    auto_clean_ref = bool(cfg.get("seedvcAutoCleanRef", cfg.get("auto_clean_ref", True)))
    ref_dereverb = bool(cfg.get("seedvcRefDereverb", cfg.get("ref_dereverb", True)))
    auto_f0_adjust = bool(cfg.get("seedvcAutoF0Adjust", cfg.get("auto_f0_adjust", False)))
    auto_octave = bool(cfg.get("seedvcAutoOctave", cfg.get("auto_octave", True)))
    stabilize_f0 = bool(cfg.get("seedvcStabilizeF0", cfg.get("stabilize_f0", True)))
    intro_gate = bool(cfg.get("seedvcIntroGate", cfg.get("intro_gate", True)))
    enhance_tone = bool(cfg.get("seedvcEnhanceTone", cfg.get("enhance_tone", True)))
    dump_intermediates = bool(
        cfg.get(
            "seedvcDumpIntermediates",
            cfg.get("dump_intermediates", (os.environ.get("VG_SEEDVC_DUMP_INTERMEDIATES") or "").strip().lower() in ("1", "true", "yes")),
        )
    )
    intermediates_dir = (out_dir / "intermediates") if dump_intermediates else None
    if intermediates_dir is not None:
        intermediates_dir.mkdir(parents=True, exist_ok=True)
    reverb_wet_requested = max(0.0, min(0.25, float(cfg.get("seedvcStudioReverbWet", cfg.get("reverb_wet", 0.0)))))
    # The previous noise-IR convolution added an artificial tail to every syllable.
    # Keep the cloud vocal stem dry; ambience belongs in the final mix.
    reverb_wet = 0.0
    bitrate_kbps = max(192, min(320, int(cfg.get("seedvcVocalBitrateKbps", cfg.get("bitrate_kbps", 320)))))

    # 1. Singing-aware clean user reference curation
    _emit_stage(progress_cb, "CLEANING_REF", 8, "正在歌唱感知优选并清洗用户参考干声（剔除朗读/吸气/杂音，对齐 -18dB）...")
    clean_ref_path = out_dir / "clean_ref.wav"
    ref_stats = prepare_clean_user_reference(
        ref_audio_path=Path(ref_vocal_path),
        out_wav_path=clean_ref_path,
        repo_root=root,
        auto_clean_ref=auto_clean_ref,
        ref_dereverb=ref_dereverb,
        target_sec=16.0,
        sr=44100,
    )

    # 2. Load Seed-VC 44.1kHz Singing DiT + BigVGAN v2 + FP32 Whisper-small + CAMPPlus + RMVPE
    _emit_stage(progress_cb, "SYNTHESIZING", 16, "正在加载 Seed-VC 44.1kHz Singing DiT 与 BigVGAN v2 模型...")
    import soundfile as sf
    import torch
    import torchaudio
    import yaml
    from scipy.signal import filtfilt, resample_poly
    from transformers import AutoFeatureExtractor, WhisperModel

    from compute_agent.vgfeat_extractor import (
        DEFAULT_HP_A,
        DEFAULT_HP_B,
        DEFAULT_HP_PADLEN,
        repair_raspy_vowel_f0_dropouts,
    )
    from modules.audio import mel_spectrogram
    from modules.bigvgan import bigvgan
    from modules.campplus.DTDNN import CAMPPlus
    from modules.commons import build_model, load_checkpoint, recursive_munch
    from modules.rmvpe import RMVPE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    dit_amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    dit_cfg_path = models_dir / REQUIRED_SEEDVC_FILES["dit_cfg"]
    use_finetuned = bool(cfg.get("seedvcUseFinetuned", ft_checkpoint_path is not None))
    use_finetuned = use_finetuned and bool(ft_checkpoint_path and Path(ft_checkpoint_path).is_file())
    dit_ckpt_path = (
        Path(ft_checkpoint_path).resolve()
        if use_finetuned
        else (models_dir / REQUIRED_SEEDVC_FILES["dit_ckpt"])
    )
    model_mode = "finetuned" if use_finetuned else "zero_shot"

    with dit_cfg_path.open("r", encoding="utf-8") as f:
        dit_cfg = yaml.safe_load(f)
    model_params = recursive_munch(dit_cfg["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    sr = int(dit_cfg["preprocess_params"]["sr"])  # 44100
    hop_length = int(dit_cfg["preprocess_params"]["spect_params"]["hop_length"])  # 512

    model, _, _, _ = load_checkpoint(
        model, None, str(dit_ckpt_path), load_only_params=True, ignore_modules=[], is_distributed=False
    )
    for k in model:
        model[k].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus.load_state_dict(torch.load(str(models_dir / REQUIRED_SEEDVC_FILES["campplus"]), map_location="cpu"))
    campplus.eval().to(device)

    bigvgan_model = bigvgan.BigVGAN.from_pretrained(
        str(models_dir / "bigvgan"), use_cuda_kernel=False, local_files_only=True
    )
    bigvgan_model.remove_weight_norm()
    bigvgan_model = bigvgan_model.eval().to(device)

    # Whisper-small 在 A100 上使用 FP32 仅耗时 <0.3s/整曲，零 FP16 量化漂移、吐字语义更精准
    whisper_dir = str(models_dir / "whisper-small")
    whisper_model = WhisperModel.from_pretrained(
        whisper_dir, torch_dtype=torch.float32, local_files_only=True
    ).to(device)
    del whisper_model.decoder
    whisper_model.eval()
    whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_dir, local_files_only=True)

    f0_extractor = RMVPE(str(rmvpe_path), is_half=False, device=device)

    mel_fn_args = {
        "n_fft": dit_cfg["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": dit_cfg["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": hop_length,
        "num_mels": dit_cfg["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr,
        "fmin": dit_cfg["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None if dit_cfg["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
        "center": False,
    }

    @torch.no_grad()
    def semantic_fn(waves_16k: torch.Tensor) -> torch.Tensor:
        ori_inputs = whisper_fe(
            [waves_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
            sampling_rate=16000,
        )
        ori_feat = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        out = whisper_model.encoder(
            ori_feat.to(whisper_model.encoder.dtype),
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        return out.last_hidden_state.to(torch.float32)[:, : waves_16k.size(-1) // 320 + 1]

    # 3. Load source dry vocal (keep exact 48kHz copy for mastering; normalize 16k copy for Whisper & RMVPE!)
    _emit_stage(progress_cb, "SYNTHESIZING", 25, "正在提取原唱 FP32 Whisper 居中语义与净化 RMVPE 歌唱音高...")
    source_load_diagnostics: Dict[str, Any] = {}
    src_48k = _load_audio_mono(Path(dry_vocal_path), 48000, root, diagnostics=source_load_diagnostics)
    source_metrics = _audio_quality_metrics(src_48k, 48000)
    source_metrics["input_non_finite_samples"] = float(source_load_diagnostics.get("non_finite_samples", 0))
    g_down = int(np.gcd(48000, sr))
    src_44k = resample_poly(src_48k, sr // g_down, 48000 // g_down).astype(np.float32)
    ref_44k, _ = sf.read(str(clean_ref_path), dtype="float32")
    if ref_44k.ndim == 2:
        ref_44k = ref_44k.mean(axis=1)

    with torch.no_grad():
        source_t = torch.from_numpy(src_44k).unsqueeze(0).float().to(device)
        ref_t = torch.from_numpy(ref_44k[: sr * 22]).unsqueeze(0).float().to(device)

        src_16k_raw = torchaudio.functional.resample(source_t, sr, 16000)
        # 编码器专用电平对齐副本（-18 dBFS），彻底消除 -32dB 轻录老歌在 RMVPE/Whisper 上的八度与信噪比退化
        src_16k_enc_np = _normalize_active_rms(
            src_16k_raw[0].cpu().numpy(), sr=16000, target_dbfs=-18.0, knee=0.80, ceil=0.92
        )
        ref_16k = torchaudio.functional.resample(ref_t, sr, 16000)

        # 先行提取 RMVPE F0 + 沙哑假掉零修复 + 外科级尾音八度/孤立毛刺净化 + 长音高频微抖稳定
        f0_ori_np = f0_extractor.infer_from_audio(ref_16k[0].cpu().numpy(), thred=0.03).astype(np.float32)
        f0_alt_raw = f0_extractor.infer_from_audio(src_16k_enc_np, thred=0.03).astype(np.float32)

        n_f0 = len(f0_alt_raw)
        trimmed = src_16k_enc_np[: n_f0 * 160]
        if len(trimmed) < n_f0 * 160:
            trimmed = np.pad(trimmed, (0, n_f0 * 160 - len(trimmed)))
        rms_100 = np.sqrt(np.mean(trimmed.reshape(n_f0, 160) ** 2, axis=1)).astype(np.float32)
        if len(src_16k_enc_np) > DEFAULT_HP_PADLEN + 4:
            filt16 = filtfilt(
                DEFAULT_HP_B, DEFAULT_HP_A, src_16k_enc_np.astype(np.float64), padlen=DEFAULT_HP_PADLEN
            ).astype(np.float32)
        else:
            filt16 = src_16k_enc_np
        f0_alt_rep, rep_stats = repair_raspy_vowel_f0_dropouts(f0_alt_raw, rms_100, filt16)
        f0_alt_clean, f0_san_stats = sanitize_singing_f0(f0_alt_rep, rms_100, stabilize_jitter=stabilize_f0)

        # 合成前 Pre-Gate：基于 F0 + RMS 双判据预先压净前奏/间奏纯漏音，从根源阻断 Whisper/DiT 脑补杂音
        pre_gate_stats: Dict[str, Any] = {}
        if intro_gate:
            pre_gate_16k, pre_gate_stats = _build_source_vocal_gate(
                src_16k_enc_np,
                sr=16000,
                f0_100=f0_alt_clean,
                lookahead_ms=90.0,
                hold_ms=160.0,
                release_ms=440.0,
                floor_gain=0.01,
            )
            src_16k_enc_np = (src_16k_enc_np * pre_gate_16k).astype(np.float32)
            # 将被前奏门限明确判为非人声的区段 F0 一并归零，避免 DiT 在静音前奏误起音
            pre_gate_100 = pre_gate_16k[::160][:n_f0]
            if len(pre_gate_100) < n_f0:
                pre_gate_100 = np.pad(pre_gate_100, (0, n_f0 - len(pre_gate_100)), constant_values=1.0)
            f0_alt_clean = np.where(pre_gate_100 <= 0.02, 0.0, f0_alt_clean).astype(np.float32)

        if intermediates_dir is not None:
            sf.write(str(intermediates_dir / "stage2_pre_gated_source_16k.wav"), src_16k_enc_np, 16000, subtype="PCM_16")

        src_16k = torch.from_numpy(src_16k_enc_np).unsqueeze(0).float().to(device)

        # Center-keep Whisper 滑窗语义提取（30s 窗 / 10s 重叠，仅取内部居中 [5s..25s]，彻底消除窗边缘字音模糊）
        total_16k = int(src_16k.size(-1))
        win_16k = 16000 * 30
        if total_16k <= win_16k:
            S_alt = semantic_fn(src_16k)
        else:
            margin_sec = 5
            core_sec = 20
            margin_16k = 16000 * margin_sec
            core_16k = 16000 * core_sec
            s_parts: List[torch.Tensor] = []
            # 首窗覆盖 [0..25s]，后续每窗推进 20s 取 [5s..25s]，末窗取至末尾
            cursor = 0
            while cursor < total_16k:
                w_st = max(0, cursor - margin_16k)
                w_ed = min(total_16k, w_st + win_16k)
                if w_ed == total_16k and w_ed - w_st < win_16k:
                    w_st = max(0, total_16k - win_16k)
                s_win = semantic_fn(src_16k[:, w_st:w_ed])
                keep_st_16k = cursor - w_st
                next_cursor = total_16k if w_ed >= total_16k else (w_st + margin_16k + core_16k)
                keep_ed_16k = next_cursor - w_st
                f_st = int(round(keep_st_16k / 320.0))
                f_ed = int(round(keep_ed_16k / 320.0))
                if next_cursor >= total_16k:
                    s_parts.append(s_win[:, f_st:])
                else:
                    s_parts.append(s_win[:, f_st:f_ed])
                cursor = next_cursor
            S_alt = torch.cat(s_parts, dim=1)

        S_ori = semantic_fn(ref_16k)
        mel = mel_spectrogram(source_t, **mel_fn_args)
        mel2 = mel_spectrogram(ref_t, **mel_fn_args)
        target_lengths = torch.LongTensor([mel.size(2)]).to(device)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(device)

        feat2 = torchaudio.compliance.kaldi.fbank(ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus(feat2.unsqueeze(0))

        # 留存未移调的原唱 100Hz 净化基频供最终母带后门限做前奏/间奏静音引导
        f0_for_post_gate = f0_alt_clean.copy()

        # 智能整八度同调音域适配（±12 半音，严格保持与伴奏同调；若已显式指定 pitch_shift 或开启 auto_f0_adjust 则尊重显式配置）
        auto_octave_info: Dict[str, Any] = {
            "enabled": auto_octave,
            "applied": False,
            "shift_semitones": 0,
            "reason": "skipped_manual_or_auto_f0",
        }
        if auto_f0_adjust:
            v_ori = f0_ori_np[f0_ori_np > 1.0]
            v_alt = f0_alt_clean[f0_alt_clean > 1.0]
            if len(v_ori) > 10 and len(v_alt) > 10:
                ratio = float(np.median(v_ori) / np.median(v_alt))
                f0_alt_clean = np.where(f0_alt_clean > 1.0, f0_alt_clean * ratio, 0.0).astype(np.float32)
        elif requested_semi_shift == 0 and auto_octave:
            smart_shift, smart_info = compute_smart_octave_shift(f0_alt_clean, f0_ori_np)
            auto_octave_info = {"enabled": True, **smart_info}
            if smart_shift != 0:
                semi_shift = smart_shift
                _emit_stage(
                    progress_cb,
                    "SYNTHESIZING",
                    30,
                    f"检测到跨音域曲目（原唱中位 {smart_info['src_f0_median_hz']}Hz vs 用户 {smart_info['ref_f0_median_hz']}Hz，差 {smart_info['gap_semitones']:+.1f} 半音），已自动整八度同调适配 {semi_shift:+d} 半音",
                )
        elif not auto_octave:
            auto_octave_info["reason"] = "disabled_by_config"

        if semi_shift != 0:
            f0_alt_clean = np.where(
                f0_alt_clean > 1.0, f0_alt_clean * (2.0 ** (semi_shift / 12.0)), 0.0
            ).astype(np.float32)

        F0_ori = torch.from_numpy(f0_ori_np).to(device)[None]
        F0_alt = torch.from_numpy(f0_alt_clean).to(device)[None]

        cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=F0_alt)
        prompt_cond, _, _, _, _ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)

        # 4. 静音感知乐句边界分块 + Overlap-Discard + BF16 DiT 流匹配 + BigVGAN v2
        max_context_window = sr // hop_length * 30  # ~2580 frames (30s total ctx)
        max_source_window = max(128, max_context_window - mel2.size(2))
        overlap_frames = min(130, max(24, max_source_window // 6))  # ~1.5s total context overlap
        total_frames = int(cond.size(1))

        # 计算与 mel 帧对齐的静音包络用于寻找安全乐句切分点
        pad_src = np.pad(src_44k, (0, max(0, total_frames * hop_length - len(src_44k))))[: total_frames * hop_length]
        ref_rms_frames = np.sqrt(np.mean(pad_src.reshape(total_frames, hop_length) ** 2, axis=1)).astype(np.float32)
        chunk_plan = _plan_silence_aware_chunks(total_frames, max_source_window, overlap_frames, ref_rms_frames)
        n_chunks = len(chunk_plan)

        # 精确零漂移 Overlap-Discard 拼接：
        # prev_tail 取自上一段切分点 s_ed 之后的右侧重叠上下文 [s_ed : s_ed + xfade_len]，
        # 与下一段切分点起始 [s_st : s_st + xfade_len] 严格同帧对齐，总采样长度零漂移！
        xfade_len = min(int(sr * 0.093), max(hop_length * 2, (overlap_frames // 4) * hop_length))
        assembled: List[np.ndarray] = []
        prev_tail: Optional[np.ndarray] = None

        for c_idx, (c_st, c_ed, k_st, k_ed) in enumerate(chunk_plan, start=1):
            pct = 32 + int(52 * ((c_idx - 1) / float(max(1, n_chunks))))
            _emit_stage(
                progress_cb,
                "SYNTHESIZING",
                pct,
                f"正在运行 Seed-VC 44.1kHz Singing DiT 扩散合成（乐句分段 {c_idx}/{n_chunks}，{diffusion_steps} 步）...",
            )
            chunk_cond = cond[:, c_st:c_ed]
            cat_cond = torch.cat([prompt_cond, chunk_cond], dim=1)

            amp_ctx = (
                torch.cuda.amp.autocast(enabled=True, dtype=dit_amp_dtype)
                if device.type == "cuda"
                else nullcontext()
            )
            with amp_ctx:
                vc_target = model.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(device),
                    mel2,
                    style2,
                    None,
                    diffusion_steps,
                    inference_cfg_rate=cfg_rate,
                )
            vc_target = vc_target[:, :, mel2.size(-1) :]
            vc_wave = bigvgan_model(vc_target.float()).squeeze().cpu().numpy().astype(np.float32)

            s_st = k_st * hop_length
            s_ed = min(len(vc_wave), k_ed * hop_length)
            if c_idx == n_chunks:
                s_ed = len(vc_wave)
            seg_wave = vc_wave[s_st:s_ed].copy()

            if prev_tail is not None and len(prev_tail) > 0 and len(seg_wave) > 0:
                blend = min(len(prev_tail), len(seg_wave))
                seg_wave = _crossfade(prev_tail[:blend], seg_wave, blend)

            assembled.append(seg_wave)

            if c_idx < n_chunks and xfade_len > 0 and s_ed < len(vc_wave):
                prev_tail = vc_wave[s_ed : min(len(vc_wave), s_ed + xfade_len)].copy()
            else:
                prev_tail = None

        wave_44k = np.concatenate(assembled).astype(np.float32)

    generated_metrics = _audio_quality_metrics(wave_44k, sr)
    if generated_metrics["non_finite_samples"] > 0:
        raise RuntimeError("DiT/BigVGAN 输出包含 NaN 或 Inf，已中止 MP3 导出")
    if intermediates_dir is not None:
        sf.write(str(intermediates_dir / "stage3_dit_bigvgan_raw_44k.wav"), wave_44k, sr, subtype="PCM_16")

    # 5. High-precision resample 44.1kHz -> 48kHz & Studio v2.1 Vocal Mastering Chain
    _emit_stage(progress_cb, "MASTERING", 86, "正在执行 48kHz 录音棚母带精修（前奏净噪门限 / 去机械刺耳 / 暖声润色 / 去齿音）与 320kbps 编码...")
    g_up = int(np.gcd(sr, 48000))
    wave_48k = resample_poly(wave_44k, 48000 // g_up, sr // g_up).astype(np.float32)
    mastered_stereo = apply_studio_vocal_chain(
        vocal_48k_mono=wave_48k,
        src_dry_48k_mono=src_48k,
        sr=48000,
        reverb_wet=reverb_wet,
        f0_100=f0_for_post_gate if intro_gate else None,
        enhance_tone=enhance_tone,
    )
    pre_guard_master_metrics = _audio_quality_metrics(mastered_stereo, 48000)
    if pre_guard_master_metrics["non_finite_samples"] > 0:
        raise RuntimeError("母带链输出包含 NaN 或 Inf，已中止 MP3 导出")
    mastered_stereo, true_peak_before_guard, true_peak_guard_gain = _guard_true_peak(
        mastered_stereo, ceiling_db=-2.0
    )
    if intermediates_dir is not None:
        sf.write(str(intermediates_dir / "stage4_mastered_48k.wav"), mastered_stereo, 48000, subtype="PCM_16")
    master_metrics = _audio_quality_metrics(mastered_stereo, 48000)

    tmp_wav = out_dir / "_baked_vocal_48k.wav"
    baked_mp3 = out_dir / "baked_vocal.mp3"
    sf.write(str(tmp_wav), mastered_stereo, 48000, subtype="PCM_16")

    ff = _find_ffmpeg(root)
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-i", str(tmp_wav),
            "-ar", "48000", "-ac", "2",
            "-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k",
            str(baked_mp3),
        ],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)

    mp3_metrics = _measure_encoded_mp3(baked_mp3, ff, sr=48000)
    elapsed = round(time.perf_counter() - t_start, 2)
    master_rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(mastered_stereo ** 2))) + 1e-9), 2)
    f0_voiced = f0_alt_clean[f0_alt_clean > 1.0]
    f0_summary = {
        "voiced_ratio": round(float(np.mean(f0_alt_clean > 1.0)), 4),
        "median_hz": round(float(np.median(f0_voiced)), 2) if len(f0_voiced) else 0.0,
        "p10_hz": round(float(np.percentile(f0_voiced, 10)), 2) if len(f0_voiced) else 0.0,
        "p90_hz": round(float(np.percentile(f0_voiced, 90)), 2) if len(f0_voiced) else 0.0,
    }
    quality_warnings: List[str] = []
    if source_metrics["input_non_finite_samples"] > 0:
        quality_warnings.append("dry_vocal 输入包含非有限采样，已置零清理")
    if int(ref_stats.get("input_non_finite_samples", 0)) > 0:
        quality_warnings.append("ref_vocal 输入包含非有限采样，已置零清理")
    if reverb_wet_requested > 0.0:
        quality_warnings.append("旧混响请求已停用；云端人声保持干声，避免随机卷积尾音增加颗粒")
    if source_metrics["near_full_scale_pct"] > 0.01:
        quality_warnings.append("dry_vocal 存在接近满刻度的采样，检查上游分离/导出是否削波")
    selection_mode = str(ref_stats.get("selection", {}).get("mode", "unknown"))
    if selection_mode != "singing":
        quality_warnings.append(f"参考声纹未确认选中歌唱段，selection.mode={selection_mode}")
    honk_pct = ref_stats.get("selection", {}).get("honk_pct")
    if honk_pct is not None and float(honk_pct) >= 48.0:
        quality_warnings.append(f"参考声纹挤嗓/鸭叫频段占比偏高：honk_pct={honk_pct}")
    if mp3_metrics["clipped_sample_pct"] > 0.0:
        quality_warnings.append("MP3 解码后检测到超过 0 dBFS 的采样")
    if mp3_metrics["true_peak_dbtp"] > -1.0:
        quality_warnings.append("MP3 编码后真峰值高于 -1 dBTP，建议降低成品电平")
    meta = {
        "engine": "seedvc_44k_dit_bigvgan_v2_studio",
        "model_mode": model_mode,
        "finetuned_requested": bool(cfg.get("seedvcUseFinetuned", ft_checkpoint_path is not None)),
        "device": str(device),
        "dit_precision": str(dit_amp_dtype).replace("torch.", ""),
        "whisper_precision": "float32",
        "sample_rate": 48000,
        "channels": 2,
        "duration_frames": int(len(mastered_stereo)),
        "duration_sec": round(len(mastered_stereo) / 48000.0, 3),
        "bitrate_kbps": bitrate_kbps,
        "diffusion_steps": diffusion_steps,
        "cfg_rate": cfg_rate,
        "pitch_shift_requested": requested_semi_shift,
        "pitch_shift_semitones": semi_shift,
        "auto_octave": auto_octave_info,
        "reverb_wet": reverb_wet,
        "reverb_wet_requested": reverb_wet_requested,
        "chunks_count": n_chunks,
        "stage_metrics": {
            "dry_input": source_metrics,
            "clean_reference": ref_stats.get("audio_metrics", {}),
            "dit_output_44k": generated_metrics,
            "master_48k": master_metrics,
            "encoded_mp3": mp3_metrics,
        },
        "f0_summary": f0_summary,
        "quality_warnings": quality_warnings,
        # Preserve the existing key for callers, but make it describe the actual MP3.
        "rms_db": round(mp3_metrics["rms_db"], 2),
        "master_rms_db": master_rms_db,
        "mp3_sample_peak_dbfs": round(mp3_metrics["sample_peak_dbfs"], 2),
        "mp3_true_peak_dbtp": round(mp3_metrics["true_peak_dbtp"], 2),
        "mp3_clipped_sample_pct": round(mp3_metrics["clipped_sample_pct"], 6),
        "mp3_duration_sec": round(mp3_metrics["duration_sec"], 3),
        "pre_guard_true_peak_dbtp": round(20.0 * np.log10(true_peak_before_guard + 1e-12), 2),
        "true_peak_guard_gain_db": round(20.0 * np.log10(true_peak_guard_gain + 1e-12), 2),
        "ref_stats": ref_stats,
        "f0_repair": {**rep_stats, **f0_san_stats},
        "pre_gate": pre_gate_stats,
        "postprocess_options": {
            "auto_octave": auto_octave,
            "stabilize_f0": stabilize_f0,
            "intro_gate": intro_gate,
            "enhance_tone": enhance_tone,
            "dump_intermediates": dump_intermediates,
        },
        "intermediates_dir": str(intermediates_dir) if intermediates_dir is not None else "",
        "elapsed_sec": elapsed,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    _emit_stage(progress_cb, "DONE", 100, f"Seed-VC Studio v2 离线合成与母带精修完成（耗时 {elapsed:.1f}s）")
    return meta
