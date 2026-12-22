# -*- coding: utf-8 -*-
"""
VocalGenie · Seed-VC 44.1kHz Singing DiT + BigVGAN v2 专业级离线歌声合成引擎
==========================================================================
完整离线链路（独立子进程运行，单首完结后 100% 释放显存）：
  1. 用户参考干声自动清洗（选最优歌唱片段 + 可选 Mel-Band-RoFormer 去混响 + 去吸气 + EQ + 响度归一）
  2. 原唱纯干声 Whisper-small 语义提取（支持 3~10 分钟整曲 30s/5s 滑窗拼接）
  3. RMVPE 音高提取 + 频谱校验防沙哑高音假掉零修复（repair_raspy_vowel_f0_dropouts）
  4. Seed-VC 44.1kHz Singing DiT 流匹配生成 + BigVGAN v2 声码器（支持 Zero-shot 或 P2 微调权重）
  5. 录音棚级离线母带人声链（85Hz HPF / 260Hz 去浑浊 / 3.2kHz 清晰度 / 9.5kHz 空气感 / 柔和压限 / 立体声 Plate 混响 / 软限幅）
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
    """供 /api/v1/health 与调度器实时检测 Seed-VC 代码仓与 5 组模型资产是否就绪。"""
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

    import importlib.util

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


def _load_audio_mono(path: Path, target_sr: int, repo_root: Path) -> np.ndarray:
    """健壮加载任意格式音频（wav/mp3/m4a/flac）为单声道 float32 numpy 数组。"""
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32)
        if sr != target_sr:
            g = int(np.gcd(int(sr), int(target_sr)))
            data = resample_poly(data, int(target_sr) // g, int(sr) // g).astype(np.float32)
        return data
    except Exception:
        # Fallback to ffmpeg pipe for m4a/aac/mp3 variants soundfile cannot decode directly
        ff = _find_ffmpeg(repo_root)
        cmd = [
            ff, "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _peaking_eq(x: np.ndarray, sr: int, f0: float, gain_db: float, Q: float) -> np.ndarray:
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
    from scipy.signal import sosfiltfilt

    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((A + 1.0 / A) * (1.0 / S - 1.0) + 2.0)
    sq = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def _soft_compressor(
    x: np.ndarray,
    sr: int,
    thresh_db: float = -19.0,
    ratio: float = 2.2,
    makeup_db: float = 1.5,
) -> np.ndarray:
    hop = max(1, sr // 100)  # 10ms
    n_fr = max(1, len(x) // hop)
    trimmed = x[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1)).astype(np.float32)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    over = np.maximum(0.0, db - thresh_db)
    gr_db = -over * (1.0 - 1.0 / ratio)
    smooth_gr = np.zeros_like(gr_db)
    cur = 0.0
    for i, g in enumerate(gr_db):
        # 柔和起音 (~25ms) + 平滑释放 (~130ms)，保留元音自然动态与圆润感
        alpha = 0.35 if g < cur else 0.08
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
    decay_sec: float = 1.35,
    predelay_ms: float = 24.0,
) -> np.ndarray:
    """温暖圆润的录音棚短板式立体声混响（带通 220Hz..4.2kHz，柔和包裹干声而不糊吐字）。"""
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

    sos_bp = butter(2, [220.0, 4200.0], btype="bandpass", fs=sr, output="sos")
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


def _soft_limit(arr: np.ndarray, knee: float = 0.86, ceil: float = 0.92) -> np.ndarray:
    a = np.abs(arr)
    over = a > knee
    out = arr.copy()
    if np.any(over):
        excess = (a[over] - knee) / (ceil - knee)
        limited = knee + (ceil - knee) * np.tanh(excess)
        out[over] = np.sign(arr[over]) * limited
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(0, np.pi / 2, overlap))[::-1] ** 2
    if len(chunk2) < overlap:
        chunk2 = chunk2.copy()
        chunk2[: len(chunk2)] = (
            chunk2[: len(chunk2)] * fade_in[: len(chunk2)]
            + (chunk1[-overlap:] * fade_out)[: len(chunk2)]
        )
    else:
        chunk2 = chunk2.copy()
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def _plan_phrase_chunk_splits(
    src_44k: np.ndarray,
    total_frames: int,
    sr: int,
    hop_length: int,
    max_source_window: int,
    pad_frames: int = 86,
) -> List[Tuple[int, int]]:
    """
    静音气口智能分段（Silence-Aware Phrase-Boundary Chunking）：
    把整首歌切分为互不重叠、首尾严格拼满 [0, total_frames) 的逻辑乐句段 [(seg_start, seg_end), ...]；
    每个切分点都自动落在相邻乐句之间的最低能量静音/气口中央，彻底杜绝固定长度盲切把字劈成两半（如“理-由”变“礼-物”）。
    """
    if total_frames <= max_source_window:
        return [(0, total_frames)]

    # 计算每 mel 帧（hop_length=512 ≈ 11.6ms）的 RMS 能量并用 ~180ms 窗口平滑，精准锁定完整静音气口中央
    needed = total_frames * hop_length
    padded = src_44k[:needed] if len(src_44k) >= needed else np.pad(src_44k, (0, needed - len(src_44k)))
    frame_rms = np.sqrt(np.mean(padded.reshape(total_frames, hop_length) ** 2, axis=1)).astype(np.float32)
    win = 16  # ~186ms
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth_rms = np.convolve(frame_rms, kernel, mode="same")

    # 逻辑段最大长度需预留左右各 pad_frames（~1.0s）的冗余上下文，确保 ctx_end - ctx_start <= max_source_window
    safe_pad = min(pad_frames, max(16, max_source_window // 6))
    max_seg_len = max(128, max_source_window - 2 * safe_pad)
    min_seg_len = max(64, min(int(6.0 * sr / hop_length), max_seg_len // 2))

    segments: List[Tuple[int, int]] = []
    seg_start = 0
    while seg_start < total_frames:
        left_pad = safe_pad if seg_start > 0 else 0
        # 若剩余全部帧（加上左侧 pad）已经能装进一个完整窗口，则直接作为最后一段收尾
        if (total_frames - seg_start) + left_pad <= max_source_window:
            segments.append((seg_start, total_frames))
            break

        # 本段可用的最大逻辑结束点（需为右侧留出 safe_pad 的前瞻上下文）
        max_end = min(total_frames - 1, seg_start + (max_source_window - left_pad - safe_pad))
        # 搜索区间：本段后半区（[seg_start + min_seg_len, max_end]），寻找最低能量气口
        search_lo = min(max_end, seg_start + max(min_seg_len, (max_end - seg_start) // 2))
        if search_lo >= max_end:
            seg_end = max_end
        else:
            local_idx = int(np.argmin(smooth_rms[search_lo : max_end + 1]))
            seg_end = search_lo + local_idx

        if seg_end <= seg_start:
            seg_end = min(total_frames, seg_start + max_seg_len)
        segments.append((seg_start, seg_end))
        seg_start = seg_end

    return segments


def _normalize_for_analysis(audio: np.ndarray) -> np.ndarray:
    """将任意录音量（哪怕手机轻录 -45 dB）统一归一化到标准分析电平，避免绝对阈值误杀轻声温暖片段。"""
    x = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p995 = float(np.percentile(np.abs(x), 99.5)) if len(x) > 0 else 0.0
    if p995 < 1e-6:
        return x
    # 将 99.5 分位峰值归一到 0.50（约 -6 dBFS），完整保留动态且不放大纯静音底噪
    scale = min(50.0, 0.50 / p995)
    return np.clip(x * scale, -1.0, 1.0).astype(np.float32)


def select_best_reference_window(audio_44k: np.ndarray, sr: int = 44100, window_sec: float = 20.0) -> np.ndarray:
    """
    从用户 5~20 分钟原始干声中自动挑选【音色最温暖圆润、胸声饱满、不挤嗓不鸭叫、无削波】的 20s 窗口：
      - 先按相对电平归一化后再算语音活跃度，彻底修复手机轻录（-45 dB）时绝对阈值误杀温暖中低音段的问题；
      - 显式奖励 120-420Hz 自然胸声厚度，强力惩罚 450-1100Hz 挤嗓/鼻音/鸭叫集中段与高频尖刺段；
      - 不再盲目追求“最大声”，避免挑中用户硬挤高音喊唱的紧绷片段。
    """
    win_len = int(sr * window_sec)
    if len(audio_44k) <= win_len:
        return audio_44k.astype(np.float32)

    raw = np.nan_to_num(audio_44k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    norm = _normalize_for_analysis(raw)

    # 先基于整轨归一化电平计算自适应语音活跃阈值
    fr_len = max(1, sr // 10)  # 100ms
    total_fr = len(norm) // fr_len
    all_fr_rms = np.sqrt(np.mean(norm[: total_fr * fr_len].reshape(total_fr, fr_len) ** 2, axis=1))
    voiced_rms = all_fr_rms[all_fr_rms > 1e-4]
    if len(voiced_rms) == 0:
        return raw[:win_len].astype(np.float32)
    active_thresh = max(0.015, 0.22 * float(np.percentile(voiced_rms, 75)))

    hop = int(sr * 2.0)  # 2 秒步进扫描
    best_score = -1e9
    best_start = 0
    for start in range(0, len(norm) - win_len + 1, hop):
        seg = norm[start : start + win_len]
        raw_seg = raw[start : start + win_len]
        if float(np.max(np.abs(seg))) < active_thresh:
            continue

        n_fr = len(seg) // fr_len
        fr_rms = np.sqrt(np.mean(seg[: n_fr * fr_len].reshape(n_fr, fr_len) ** 2, axis=1))
        active_ratio = float(np.mean(fr_rms > active_thresh))
        if active_ratio < 0.20:
            continue

        # 真实数字削波只在原始轨上判定
        clip_ratio = float(np.mean(np.abs(raw_seg) > 0.97))

        # 声学共振峰分频段评分：奖励自然胸声(120-420Hz)，严惩挤嗓鸭叫区(450-1100Hz > 48%)
        sub = seg[::2]
        spec = np.abs(np.fft.rfft(sub * np.hanning(len(sub)))) ** 2
        freqs = np.fft.rfftfreq(len(sub), 2.0 / sr)
        # 忽略 80Hz 以下近讲风声/环境低频噪声
        valid_mask = freqs >= 80.0
        total_e = float(np.sum(spec[valid_mask])) + 1e-12
        chest_ratio = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 420.0)])) / total_e
        honk_ratio = float(np.sum(spec[(freqs >= 450.0) & (freqs <= 1100.0)])) / total_e
        clarity_ratio = float(np.sum(spec[(freqs >= 1100.0) & (freqs <= 3500.0)])) / total_e
        harsh_ratio = float(np.sum(spec[(freqs >= 4500.0) & (freqs <= 9500.0)])) / total_e

        # 有效语音占比达 0.60~0.85 即满分（不鼓励无停顿硬喊）
        activity_score = min(active_ratio, 0.85) * 2.2
        # 胸声饱满奖励（理想区间 0.25~0.50），过薄(<0.22)额外惩罚
        chest_score = min(chest_ratio, 0.48) * 3.8 - max(0.0, 0.22 - chest_ratio) * 4.0
        # 鼻音/挤嗓/鸭叫惩罚（450-1100Hz 超过 48% 时指数级拉低分数）
        honk_penalty = max(0.0, honk_ratio - 0.48) * 5.0
        # 温和清晰度奖励 + 刺耳高频惩罚
        clarity_score = min(clarity_ratio, 0.22) * 1.4
        score = activity_score + chest_score + clarity_score - honk_penalty - harsh_ratio * 2.0 - clip_ratio * 12.0
        if score > best_score:
            best_score = score
            best_start = start

    return raw[best_start : best_start + win_len].astype(np.float32)


def prepare_clean_user_reference(
    ref_audio_path: Path,
    out_wav_path: Path,
    repo_root: Path,
    auto_clean_ref: bool = True,
    apply_dereverb: bool = False,
    target_sec: float = 18.0,
    sr: int = 44100,
) -> Dict[str, Any]:
    """
    自动清洗用户干声（保持本人自然胸声厚度与圆润连贯 phrasing，绝不硬切字/绝不选挤嗓段）：
      1) 先做 70Hz 柔和高通去除极低频轰鸣，再按自适应电平选出胸声最温暖、最松弛、无鸭叫挤嗓的 20s 片段；
      2) 仅当显式开启 apply_dereverb=True 且算力机已安装 Mel-Band-RoFormer 时才做去混响；
      3) 仅裁掉 >0.65s 的超长死静音与头尾空白（top_db=34 + 150ms 保护边界），完整保留自然呼吸与字间连贯性；
      4) 温和防尖峰归一至 -17.5 dBFS RMS（峰值上限 -1.5 dBFS），避免偶发口水/爆破音把整体参考电平压得过低。
    """
    import librosa
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    raw = _load_audio_mono(ref_audio_path, sr, repo_root)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if auto_clean_ref and len(raw) > 32:
        # 先在选段前去除 70Hz 以下极低频近讲轰鸣/DC，防止低频风声干扰窗口评分
        sos_hp = butter(4, 70.0, btype="highpass", fs=sr, output="sos")
        raw = sosfiltfilt(sos_hp, raw.astype(np.float64)).astype(np.float32)

    seg = select_best_reference_window(raw, sr=sr, window_sec=min(22.0, max(target_sec + 2.0, 20.0)))

    dereverb_applied = False
    if auto_clean_ref and apply_dereverb:
        try:
            from compute_agent.roformer_separator import check_roformer_models_status, run_single_roformer_dereverb

            rf_status = check_roformer_models_status(repo_root)
            if rf_status.get("files_ready"):
                seg = run_single_roformer_dereverb(seg, sr=sr, repo_root=repo_root, mode="less_aggressive")
                dereverb_applied = True
        except Exception:
            dereverb_applied = False

    # 先对选出的窗口做初步归一化，再温和裁剪超长死静音（保留 <0.65s 的自然换气与停顿，绝不在字中硬切）
    seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-8
    seg = (seg * (10.0 ** (-18.0 / 20.0) / seg_rms)).astype(np.float32)

    intervals = librosa.effects.split(seg, top_db=34, frame_length=2048, hop_length=512)
    merged_intervals: List[Tuple[int, int]] = []
    min_gap_samples = int(sr * 0.65)
    pad = int(sr * 0.14)
    for st, ed in intervals:
        s0 = max(0, int(st) - pad)
        e0 = min(len(seg), int(ed) + pad)
        if merged_intervals and s0 - merged_intervals[-1][1] <= min_gap_samples:
            merged_intervals[-1] = (merged_intervals[-1][0], max(merged_intervals[-1][1], e0))
        else:
            merged_intervals.append((s0, e0))

    pieces: List[np.ndarray] = []
    fade = int(sr * 0.030)
    max_samples = int(sr * target_sec)
    total = 0
    for s0, e0 in merged_intervals:
        if e0 - s0 < int(sr * 0.35):
            continue
        chunk = seg[s0:e0].copy()
        if len(chunk) > 2 * fade:
            chunk[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            chunk[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        pieces.append(chunk)
        total += len(chunk)
        if total >= max_samples:
            break

    clean = np.concatenate(pieces) if pieces else seg
    if len(clean) > max_samples:
        clean = clean[:max_samples]
        if len(clean) > fade:
            clean[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    elif len(clean) < int(sr * 3.0):
        clean = seg[: min(len(seg), max_samples)]

    # 归一化至 -17.5 dBFS RMS，对偶发单点瞬态尖峰先做温和软限幅（-1.5 dBFS），避免尖峰拖低整段有效响度
    rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-8
    target_rms = 10.0 ** (-17.5 / 20.0)
    clean = clean * (target_rms / rms)
    clean = _soft_limit(clean, knee=0.72, ceil=0.84)

    # 在参考干声末尾追加 0.35s 干净静音隔离带，防止参考音尾音的韵母/气声在 DiT 拼接处直接渗入目标歌曲开头导致吞字/串音
    tail_pad = np.zeros(int(sr * 0.35), dtype=np.float32)
    clean_out = np.concatenate([clean, tail_pad]).astype(np.float32)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), clean_out, sr, subtype="PCM_16")
    final_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(clean ** 2))) + 1e-9)
    return {
        "duration_sec": round(len(clean_out) / float(sr), 2),
        "rms_db": round(final_rms_db, 2),
        "dereverb_applied": dereverb_applied,
        "auto_clean_ref": bool(auto_clean_ref),
    }


def apply_studio_vocal_chain(
    vocal_48k_mono: np.ndarray,
    src_dry_48k_mono: np.ndarray,
    sr: int = 48000,
    reverb_wet: float = 0.0,
) -> np.ndarray:
    """
    温暖圆润取向的录音棚级离线母带人声链，输出 48kHz 立体声 float32（作为 CLOUD_BAKED 的 baked_vocal 轨，
    客户端播放时与母带 accomp 轨实时叠加混合，完整保留音量调节、切原唱/自己唱与直播功能）。
    """
    from scipy.signal import butter, sosfiltfilt

    n = min(len(vocal_48k_mono), len(src_dry_48k_mono))
    if n <= 0:
        return np.zeros((sr, 2), dtype=np.float32)

    v = vocal_48k_mono[:n].astype(np.float32)
    ref = src_dry_48k_mono[:n].astype(np.float32)

    # 1. 平滑句尾静音门控（释放 ~160ms，完整保留自然尾音与圆润衰减，不截断气声）
    hop = sr // 100
    n_fr = max(1, n // hop)
    ref_rms = np.sqrt(np.mean(ref[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
    gate = np.clip((ref_rms - 0.0020) / (0.010 - 0.0020), 0.0, 1.0)
    g_sm = np.zeros_like(gate)
    cur = 0.0
    for i, val in enumerate(gate):
        cur = max(float(val), cur * 0.94)
        g_sm[i] = cur
    g_full = np.interp(
        np.arange(n, dtype=np.float32),
        np.arange(n_fr, dtype=np.float32) * hop + hop * 0.5,
        g_sm,
    )
    v = (v * g_full).astype(np.float32)

    # 2. 温暖圆润录音棚 EQ：75Hz 柔和高通 + +1.5dB@180Hz 胸声圆润 + -0.8dB@380Hz 轻去箱声
    #    + +0.8dB@2.8kHz 温和清晰度 + -1.4dB@5.5kHz 柔化数码尖刺 + +0.8dB@10kHz 丝滑空气感
    sos_hp = butter(4, 75.0, btype="highpass", fs=sr, output="sos")
    v = sosfiltfilt(sos_hp, v.astype(np.float64)).astype(np.float32)
    v = _peaking_eq(v, sr, 180.0, +1.5, 0.9)
    v = _peaking_eq(v, sr, 380.0, -0.8, 1.2)
    v = _peaking_eq(v, sr, 2800.0, +0.8, 0.9)
    v = _peaking_eq(v, sr, 5500.0, -1.4, 1.4)
    v = _high_shelf_eq(v, sr, 10000.0, +0.8, 0.7)

    # 3. 柔和光学感人声压限（保留自然起音与饱满动态）
    v = _soft_compressor(v, sr, thresh_db=-19.0, ratio=2.0, makeup_db=1.2)

    # 4. 匹配原唱有效响度，并封顶在 -14.5 dBFS 避免过热母带把人声顶进限幅饱和削波区
    act_mask = ref_rms >= 0.035
    if int(np.count_nonzero(act_mask)) > 20:
        v_rms_fr = np.sqrt(np.mean(v[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1)).astype(np.float32)
        max_safe_rms = 10.0 ** (-14.5 / 20.0)
        target_rms = min(float(np.median(ref_rms[act_mask])), max_safe_rms)
        cur_rms = float(np.median(v_rms_fr[act_mask])) + 1e-6
        v = v * float(np.clip(target_rms / cur_rms, 0.4, 2.5))

    # 5. 温暖短板式立体声混响（220Hz..4.2kHz）与留足 -1.5 dBFS 真峰值余量的透明软限幅（防 MP3 编码间样本削波）
    v_stereo = _studio_plate_reverb(v, sr, wet=max(0.0, min(0.25, float(reverb_wet))), decay_sec=1.35, predelay_ms=24.0)

    # Pad back to exact source length if truncated by rounding
    if len(v_stereo) < len(src_dry_48k_mono):
        pad_len = len(src_dry_48k_mono) - len(v_stereo)
        v_stereo = np.vstack([v_stereo, np.zeros((pad_len, 2), dtype=np.float32)])
    return _soft_limit(v_stereo, knee=0.76, ceil=0.84)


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
    执行完整 Seed-VC 离线合成任务并产出 baked_vocal.mp3 + clean_ref.wav + meta.json。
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
    cfg_rate = max(0.0, min(1.0, float(cfg.get("seedvcCfgRate", cfg.get("cfg_rate", 0.52)))))
    semi_shift = max(-12, min(12, int(cfg.get("seedvcPitchShift", cfg.get("pitch_shift", 0)))))
    auto_clean_ref = bool(cfg.get("seedvcAutoCleanRef", cfg.get("auto_clean_ref", True)))
    apply_dereverb = bool(cfg.get("seedvcRefDereverb", cfg.get("ref_dereverb", False)))
    auto_octave_f0 = bool(cfg.get("seedvcAutoF0Adjust", cfg.get("auto_f0_adjust", False)))
    reverb_wet = max(0.0, min(0.25, float(cfg.get("seedvcStudioReverbWet", cfg.get("reverb_wet", 0.08)))))
    bitrate_kbps = max(192, min(320, int(cfg.get("seedvcVocalBitrateKbps", cfg.get("bitrate_kbps", 320)))))

    # 1. Clean user reference vocal (10.5s 黄金参考长度 + 0.35s 尾静音隔离，给每段 DiT 留出 ~19s 大上下文并大幅减少分段数)
    _emit_stage(progress_cb, "CLEANING_REF", 8, "正在自动优选并清洗用户参考干声（保留自然胸声厚度与个人共鸣）...")
    clean_ref_path = out_dir / "clean_ref.wav"
    ref_stats = prepare_clean_user_reference(
        ref_audio_path=Path(ref_vocal_path),
        out_wav_path=clean_ref_path,
        repo_root=root,
        auto_clean_ref=auto_clean_ref,
        apply_dereverb=apply_dereverb,
        target_sec=10.5,
        sr=44100,
    )

    # 2. Load Seed-VC 44.1kHz Singing DiT + BigVGAN v2 + Whisper-small + CAMPPlus + RMVPE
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
    use_half = device.type == "cuda"

    dit_cfg_path = models_dir / REQUIRED_SEEDVC_FILES["dit_cfg"]
    dit_ckpt_path = (
        Path(ft_checkpoint_path).resolve()
        if ft_checkpoint_path and Path(ft_checkpoint_path).is_file()
        else (models_dir / REQUIRED_SEEDVC_FILES["dit_ckpt"])
    )
    model_mode = "finetuned" if (ft_checkpoint_path and Path(ft_checkpoint_path).is_file()) else "zero_shot"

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

    whisper_dir = str(models_dir / "whisper-small")
    whisper_dtype = torch.float16 if use_half else torch.float32
    whisper_model = WhisperModel.from_pretrained(
        whisper_dir, torch_dtype=whisper_dtype, local_files_only=True
    ).to(device)
    del whisper_model.decoder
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

    # 3. Load source dry vocal (keep exact 48kHz copy for mastering & exact duration alignment)
    _emit_stage(progress_cb, "SYNTHESIZING", 25, "正在提取原唱 Whisper 语义与 RMVPE 抗沙哑防掉零音高...")
    src_48k = _load_audio_mono(Path(dry_vocal_path), 48000, root)
    g_down = int(np.gcd(48000, sr))
    src_44k = resample_poly(src_48k, sr // g_down, 48000 // g_down).astype(np.float32)
    ref_44k, _ = sf.read(str(clean_ref_path), dtype="float32")
    if ref_44k.ndim == 2:
        ref_44k = ref_44k.mean(axis=1)

    with torch.no_grad():
        source_t = torch.from_numpy(src_44k).unsqueeze(0).float().to(device)
        ref_t = torch.from_numpy(ref_44k[: sr * 25]).unsqueeze(0).float().to(device)

        src_16k = torchaudio.functional.resample(source_t, sr, 16000)
        ref_16k = torchaudio.functional.resample(ref_t, sr, 16000)

        # Full-song Whisper semantic extraction (30s windows with 6s overlap, center-keep so every frame has >=3s left & right context!)
        total_samples_16k = int(src_16k.size(-1))
        total_s_frames = total_samples_16k // 320 + 1
        if total_samples_16k <= 16000 * 30:
            S_alt = semantic_fn(src_16k)
        else:
            win_samples = 16000 * 30
            margin_sec = 3
            step_samples = 16000 * (30 - 2 * margin_sec)  # 24s stride, 6s overlap
            margin_frames = 50 * margin_sec  # 150 frames = 3.0s
            keep_end_frame = 50 * (30 - margin_sec)  # 1350 frames = 27.0s
            s_alt_list = []
            st = 0
            while st < total_samples_16k:
                ed = min(total_samples_16k, st + win_samples)
                chunk = src_16k[:, st:ed]
                s_part = semantic_fn(chunk)
                is_first = st == 0
                is_last = ed >= total_samples_16k
                lo = 0 if is_first else margin_frames
                hi = s_part.size(1) if is_last else min(s_part.size(1), keep_end_frame)
                if hi > lo:
                    s_alt_list.append(s_part[:, lo:hi])
                if is_last:
                    break
                st += step_samples
            S_alt = torch.cat(s_alt_list, dim=1)[:, :total_s_frames]

        S_ori = semantic_fn(ref_16k)
        mel = mel_spectrogram(source_t, **mel_fn_args)
        mel2 = mel_spectrogram(ref_t, **mel_fn_args)
        target_lengths = torch.LongTensor([mel.size(2)]).to(device)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(device)

        feat2 = torchaudio.compliance.kaldi.fbank(ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus(feat2.unsqueeze(0))

        # RMVPE F0 extraction + spectral raspy-vowel dropout repair
        f0_ori_np = f0_extractor.infer_from_audio(ref_16k[0].cpu().numpy(), thred=0.03).astype(np.float32)
        src_16k_np = src_16k[0].cpu().numpy().astype(np.float32)
        f0_alt_raw = f0_extractor.infer_from_audio(src_16k_np, thred=0.03).astype(np.float32)

        n_f0 = len(f0_alt_raw)
        trimmed = src_16k_np[: n_f0 * 160]
        if len(trimmed) < n_f0 * 160:
            trimmed = np.pad(trimmed, (0, n_f0 * 160 - len(trimmed)))
        rms_100 = np.sqrt(np.mean(trimmed.reshape(n_f0, 160) ** 2, axis=1)).astype(np.float32)
        if len(src_16k_np) > DEFAULT_HP_PADLEN + 4:
            filt16 = filtfilt(DEFAULT_HP_B, DEFAULT_HP_A, src_16k_np.astype(np.float64), padlen=DEFAULT_HP_PADLEN).astype(np.float32)
        else:
            filt16 = src_16k_np
        f0_alt_rep, rep_stats = repair_raspy_vowel_f0_dropouts(f0_alt_raw, rms_100, filt16)

        effective_semi_shift = semi_shift
        if auto_octave_f0 and semi_shift == 0:
            v_ori = f0_ori_np[f0_ori_np > 30.0]
            v_alt = f0_alt_rep[f0_alt_rep > 30.0]
            if len(v_ori) > 20 and len(v_alt) > 20:
                gap_semi = 12.0 * float(np.log2(float(np.median(v_ori)) / float(np.median(v_alt))))
                # 仅在跨性别/音域差超过 8 半音时做整八度对齐（±12），保证与原伴奏 100% 同调不跑调
                if gap_semi >= 8.0:
                    effective_semi_shift = 12
                elif gap_semi <= -8.0:
                    effective_semi_shift = -12
        if effective_semi_shift != 0:
            f0_alt_rep = np.where(f0_alt_rep > 1.0, f0_alt_rep * (2.0 ** (effective_semi_shift / 12.0)), 0.0).astype(np.float32)

        F0_ori = torch.from_numpy(f0_ori_np).to(device)[None]
        F0_alt = torch.from_numpy(f0_alt_rep).to(device)[None]

        cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=F0_alt)
        prompt_cond, _, _, _, _ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)

        # 4. Silence-Aware Phrase-Boundary DiT synthesis + Overlap-Discard + BigVGAN v2 vocoder
        # 静音气口分段 + 前后 1.0s 冗余上下文丢弃：绝不在字中盲切，且丢弃每段首尾不稳定边缘，彻底根治跨段吐字变味/吞字！
        max_context_window = sr // hop_length * 30
        half_ov_frames = 8
        overlap_frame_len = half_ov_frames * 2  # 16 frames (~186ms) centered inside silence gap
        overlap_wave_len = overlap_frame_len * hop_length
        max_source_window = max(256, max_context_window - int(mel2.size(2)))
        total_frames = int(cond.size(1))
        pad_frames = min(86, max(16, max_source_window // 6))  # ~1.0s lookbehind/lookahead

        segments = _plan_phrase_chunk_splits(
            src_44k=src_44k,
            total_frames=total_frames,
            sr=sr,
            hop_length=hop_length,
            max_source_window=max_source_window,
            pad_frames=pad_frames,
        )
        est_chunks = len(segments)

        chunks: List[np.ndarray] = []
        prev_tail: Optional[np.ndarray] = None

        for idx_seg, (seg_start, seg_end) in enumerate(segments):
            chunk_idx = idx_seg + 1
            is_first = idx_seg == 0
            is_last = idx_seg == est_chunks - 1
            pct = 32 + int(50 * min(1.0, idx_seg / float(est_chunks)))
            _emit_stage(
                progress_cb,
                "SYNTHESIZING",
                pct,
                f"正在运行 Seed-VC 44.1kHz Singing DiT 气口智能分段合成（乐句段 {chunk_idx}/{est_chunks}，{diffusion_steps} 步）...",
            )

            ctx_start = max(0, seg_start - (0 if is_first else pad_frames))
            ctx_end = min(total_frames, seg_end + (0 if is_last else pad_frames))
            chunk_cond = cond[:, ctx_start:ctx_end]
            cat_cond = torch.cat([prompt_cond, chunk_cond], dim=1)

            amp_ctx = (
                torch.cuda.amp.autocast(enabled=True, dtype=torch.float16)
                if use_half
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
            vc_wave_np = bigvgan_model(vc_target.float()).squeeze().detach().cpu().numpy().astype(np.float32)

            # 精确裁剪掉前后不稳定的 pad 边缘，只保留中心高质量乐句 + 静音交叉淡变重叠区
            rel_start = seg_start - ctx_start
            rel_end = seg_end - ctx_start
            keep_l_frames = 0 if is_first else max(0, rel_start - half_ov_frames)
            keep_r_frames = (ctx_end - ctx_start) if is_last else min(ctx_end - ctx_start, rel_end + half_ov_frames)

            w_l = keep_l_frames * hop_length
            w_r = len(vc_wave_np) if is_last else min(len(vc_wave_np), keep_r_frames * hop_length)
            piece = vc_wave_np[w_l:w_r]

            if is_first and is_last:
                chunks.append(piece)
            elif is_first:
                if len(piece) > overlap_wave_len:
                    chunks.append(piece[:-overlap_wave_len])
                    prev_tail = piece[-overlap_wave_len:].copy()
                else:
                    chunks.append(piece)
                    prev_tail = None
            elif is_last:
                if prev_tail is not None and len(piece) >= len(prev_tail):
                    chunks.append(_crossfade(prev_tail, piece, len(prev_tail)))
                else:
                    chunks.append(piece)
            else:
                if prev_tail is not None and len(piece) >= len(prev_tail):
                    piece = _crossfade(prev_tail, piece, len(prev_tail))
                if len(piece) > overlap_wave_len:
                    chunks.append(piece[:-overlap_wave_len])
                    prev_tail = piece[-overlap_wave_len:].copy()
                else:
                    chunks.append(piece)
                    prev_tail = None

        wave_44k = np.concatenate(chunks).astype(np.float32)

    # 5. High-precision resample 44.1kHz -> 48kHz & Studio Mastering Vocal Chain
    _emit_stage(progress_cb, "MASTERING", 86, "正在执行 48kHz 录音棚人声母带链（动态 EQ / 压限 / Plate 混响）与 320kbps MP3 编码...")
    g_up = int(np.gcd(sr, 48000))
    wave_48k = resample_poly(wave_44k, 48000 // g_up, sr // g_up).astype(np.float32)
    mastered_stereo = apply_studio_vocal_chain(
        vocal_48k_mono=wave_48k,
        src_dry_48k_mono=src_48k,
        sr=48000,
        reverb_wet=reverb_wet,
    )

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

    elapsed = round(time.perf_counter() - t_start, 2)
    rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(mastered_stereo ** 2))) + 1e-9), 2)
    meta = {
        "engine": "seedvc_44k_dit_bigvgan_v2",
        "model_mode": model_mode,
        "device": str(device),
        "sample_rate": 48000,
        "channels": 2,
        "duration_frames": int(len(mastered_stereo)),
        "duration_sec": round(len(mastered_stereo) / 48000.0, 3),
        "bitrate_kbps": bitrate_kbps,
        "diffusion_steps": diffusion_steps,
        "cfg_rate": cfg_rate,
        "pitch_shift_semitones": semi_shift,
        "reverb_wet": reverb_wet,
        "rms_db": rms_db,
        "ref_stats": ref_stats,
        "f0_repair": rep_stats,
        "elapsed_sec": elapsed,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    _emit_stage(progress_cb, "DONE", 100, f"Seed-VC 离线合成与母带精修完成（耗时 {elapsed:.1f}s）")
    return meta
