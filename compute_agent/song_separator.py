#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
歌灵 VocalGenie · 多阶段纯净人声分离模块（为 RVC v2 推理打造，PC CPU 验证 / NVIDIA GPU 无缝部署）。

解决的核心问题：
    单步 `Inst_HQ_3` 模型采用「原曲 - 伴奏 = 人声」反减策略，容易把立体声残余混响、
    垫唱和声（Backing Vocals）以及拖音末尾的微弱鼻音/气息残余留在人声轨中；
    直接送入 RVC v2 推理时，弱残余会在句尾（如长拖音结束后）被声码器放大并引发音高乱跳或电音怪声。

本模块采用纯 ONNX Runtime 多阶段串联清洗架构（支持 CUDA / DirectML / CPU 自动切换）：
    Stage 1 (主提取): `UVR-MDX-NET-Voc_FT.onnx` 直接预测 Vocals（避免伴奏反减引入底噪）；
                      如需伴奏轨，同步用 `UVR-MDX-NET-Inst_HQ_3.onnx` 提取纯净伴奏并抑制人声泄漏。
    Stage 2 (去和声): `UVR_MDXNET_KARA_2.onnx` 剥离垫唱和声 / 合唱，仅保留居中主唱（Lead Vocals）。
    Stage 3 (去混响): `Reverb_HQ_By_FoxJoy.onnx` 剥离长拖音末尾的大厅混响尾音与空间感残余。
    Stage 4 (后处理): 80Hz 零相位高通滤波 + 句尾声像居中（抑制极弱宽声场泄漏）+ Lookahead 平滑静音门控。

既可作为独立 Python SDK 直接嵌入你的 FastAPI / RVC v2 API 服务端，也可通过 CLI 在本机测试效果：
    from clean_vocal_separator import CleanVocalSeparator, CleanSeparationConfig

    sep = CleanVocalSeparator(model_dir="models/separation", device="auto", preload=True)
    res = sep.separate_file("song.mp3", output_dir="out_sep", save_intermediates=True)
    # res.clean_vocals_48k 可直接送入 RVC v2 推理
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

_ORT_DLL_HANDLES: List[Any] = []
_ORT_CUDA_DLLS_PRELOADED = False


def preload_venv_cuda_dlls() -> List[str]:
    """
    Windows 关键修复：requirments_cu118_py312.txt 将 CUDA 11.8 / cuDNN 8 DLL 安装在
    `.venv/Lib/site-packages/nvidia/*/bin/`（不在系统 PATH 中）。
    onnxruntime-gpu 1.18.x 创建 CUDAExecutionProvider 时依赖 Windows LoadLibrary 查找
    cublas64_11.dll / cudnn64_8.dll / cufft64_10.dll / cudart64_110.dll；若未把虚拟环境的
    nvidia/*/bin 置于 PATH 最前面并预加载，就会因命中错误的系统 CUDA_PATH 或找不到 cuDNN 8
    抛出 `CUDA_PATH is set but CUDA wasnt able to be loaded`。
    """
    global _ORT_CUDA_DLLS_PRELOADED
    if os.name != "nt" or _ORT_CUDA_DLLS_PRELOADED:
        return []
    _ORT_CUDA_DLLS_PRELOADED = True

    import ctypes

    candidates: List[Path] = []
    # 1) 优先扫描当前 Python 环境的 site-packages/nvidia/*/bin 与 torch/lib
    py_prefix = Path(sys.prefix)
    sp_roots: List[Path] = [py_prefix / "Lib" / "site-packages"]
    for sp_str in list(sys.path):
        if sp_str:
            sp_roots.append(Path(sp_str))

    # 按依赖顺序优先放 runtime -> cublas -> cufft -> nvrtc -> cudnn
    nv_order = ("cuda_runtime", "cublas", "cufft", "cuda_nvrtc", "cudnn")
    for sp in sp_roots:
        nv_root = sp / "nvidia"
        if nv_root.is_dir():
            for name in nv_order:
                bdir = nv_root / name / "bin"
                if bdir.is_dir():
                    candidates.append(bdir)
            try:
                for child in sorted(nv_root.iterdir()):
                    bdir = child / "bin"
                    if bdir.is_dir():
                        candidates.append(bdir)
            except OSError:
                pass
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            candidates.append(torch_lib)

    seen: set = set()
    added: List[str] = []
    prepend_dirs: List[str] = []
    cur_path = os.environ.get("PATH", "")
    cur_path_low = cur_path.lower()
    for d in candidates:
        try:
            rd = d.resolve()
        except OSError:
            continue
        key = str(rd).lower()
        if key in seen or not rd.is_dir():
            continue
        seen.add(key)
        ds = str(rd)
        try:
            if hasattr(os, "add_dll_directory"):
                _ORT_DLL_HANDLES.append(os.add_dll_directory(ds))
        except Exception:
            pass
        if ds.lower() not in cur_path_low:
            prepend_dirs.append(ds)
        added.append(ds)

    if prepend_dirs:
        os.environ["PATH"] = os.pathsep.join(prepend_dirs) + os.pathsep + cur_path

    # 按底层依赖顺序主动预加载核心 CUDA/cuDNN DLL，确保 Windows LoadLibrary 直接复用 .venv 正确版本
    preload_patterns = (
        "cudart64_*.dll",
        "cublasLt64_*.dll",
        "cublas64_*.dll",
        "cufft64_*.dll",
        "nvrtc-builtins64_*.dll",
        "nvrtc64_*.dll",
        "zlibwapi.dll",
        "cudnn64_*.dll",
        "cudnn_ops_infer64_*.dll",
        "cudnn_cnn_infer64_*.dll",
        "cudnn_ops64_*.dll",
        "cudnn_cnn64_*.dll",
    )
    loaded_names: set = set()
    for pat in preload_patterns:
        for ds in added:
            dpath = Path(ds)
            for dll in sorted(dpath.glob(pat)):
                low_name = dll.name.lower()
                if low_name in loaded_names:
                    continue
                try:
                    ctypes.WinDLL(str(dll))
                    loaded_names.add(low_name)
                except OSError:
                    pass
    return added


preload_venv_cuda_dlls()
import onnxruntime as ort

INTERNAL_SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 44100


@dataclass(frozen=True)
class MdxModelSpec:
    """单个 UVR MDX-Net ONNX 模型的 STFT 与通道配置。"""

    key: str
    filename: str
    dim_f: int
    dim_t: int
    n_fft: int
    hop_length: int
    compensate: float
    primary_stem: str  # "Vocals" | "Instrumental" | "Reverb"
    is_karaoke: bool = False
    sample_rate: int = MODEL_SAMPLE_RATE
    zero_dc_bins: int = 3
    download_url: str = ""
    sha256: str = ""


# 已实测校验（结合 Politrees/UVR_resources ONNX 实包与 TRvlvr model_data.json 尾部 MD5 参数）
BUILTIN_MODEL_SPECS: Dict[str, MdxModelSpec] = {
    "voc_ft": MdxModelSpec(
        key="voc_ft",
        filename="UVR-MDX-NET-Voc_FT.onnx",
        dim_f=3072,
        dim_t=256,
        n_fft=7680,
        hop_length=1024,
        compensate=1.021,
        primary_stem="Vocals",
        download_url="https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR-MDX-NET-Voc_FT.onnx",
        sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
    ),
    "inst_hq3": MdxModelSpec(
        key="inst_hq3",
        filename="UVR-MDX-NET-Inst_HQ_3.onnx",
        dim_f=3072,
        dim_t=256,
        n_fft=6144,
        hop_length=1024,
        compensate=1.022,
        primary_stem="Instrumental",
        download_url="https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR-MDX-NET-Inst_HQ_3.onnx",
        sha256="317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc",
    ),
    "kara_2": MdxModelSpec(
        key="kara_2",
        filename="UVR_MDXNET_KARA_2.onnx",
        dim_f=2048,
        dim_t=256,
        n_fft=5120,
        hop_length=1024,
        compensate=1.065,
        primary_stem="Instrumental",
        is_karaoke=True,
        download_url="https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR_MDXNET_KARA_2.onnx",
        sha256="bf32e15105a09c0f7dddd2b67346146334d6f3ecb399ed7638eba2ab07cbf5f4",
    ),
    "reverb_hq": MdxModelSpec(
        key="reverb_hq",
        filename="Reverb_HQ_By_FoxJoy.onnx",
        dim_f=3072,
        dim_t=512,
        n_fft=6144,
        hop_length=1024,
        compensate=1.035,
        primary_stem="Reverb",
        download_url="https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Reverb_HQ_By_FoxJoy.onnx",
        sha256="233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80",
    ),
}


@dataclass
class CleanSeparationConfig:
    """多阶段纯净人声分离参数配置。"""

    # 预设模式："natural"（默认高还原，正唱保真+句尾自适应去混响）| "dry"（全程强干声）| "pure_voc_ft"（纯 Voc_FT 极速保真）
    preset: str = "natural"

    # Stage 开关
    use_voc_ft: bool = True
    use_karaoke: bool = True
    use_dereverb: bool = True
    extract_accompaniment: bool = True
    use_dsp_cleanup: bool = True

    # 滑窗重叠率与推理精度
    overlap: float = 0.5
    denoise_mdx: bool = False  # True 时执行正反相二次推理降噪（2 倍耗时）

    # 清洗强度
    karaoke_strength: float = 1.0   # 和声/合唱剥离系数 (0~1.15)
    dereverb_strength: float = 1.0  # 全程去混响上限系数 (0~1.15)

    # 自适应去混响（避免全程暴力减混响造成频谱空洞与机器声）
    dereverb_adaptive: bool = True
    dereverb_body_strength: float = 0.10  # 主唱正唱段去混响比例（0.10 = 保留 90% 原声肉感与空气感）
    dereverb_tail_strength: float = 1.00  # 句尾衰减/停顿期去混响比例（1.0 = 全额剥离尾音混响）
    dereverb_active_db: float = -28.0
    dereverb_tail_db: float = -40.0

    # Stage 4: RVC 友好型干声 DSP 调理
    highpass_hz: float = 80.0
    center_focus_strength: float = 0.35  # 弱信号/尾音期柔和压制宽声场残余 (0~1)
    gate_threshold_db: float = -42.0     # 低于此 dBFS 判定为尾音/底噪残余（<= -100 关闭）
    gate_floor_db: float = -32.0         # 门控关断后的衰减地板（保持过渡自然）
    gate_lookahead_ms: float = 18.0
    gate_hold_ms: float = 85.0
    gate_release_ms: float = 200.0

    # 伴奏残余抑制（沿用歌灵 Mid/Side 维纳抑制）
    accomp_residual_suppression_db: float = -12.0

    # 输出采样率与声道
    output_sample_rate: int = INTERNAL_SAMPLE_RATE
    output_mono: bool = False

    @classmethod
    def from_preset(cls, preset: str = "natural", **overrides: Any) -> "CleanSeparationConfig":
        name = preset.lower().strip()
        if name == "natural":
            base = cls(preset="natural")
        elif name == "dry":
            base = cls(
                preset="dry",
                dereverb_adaptive=False,
                dereverb_strength=1.0,
                center_focus_strength=0.75,
                gate_threshold_db=-40.0,
                gate_floor_db=-36.0,
            )
        elif name == "pure_voc_ft":
            base = cls(
                preset="pure_voc_ft",
                use_karaoke=False,
                use_dereverb=False,
                center_focus_strength=0.25,
                gate_threshold_db=-42.0,
                gate_floor_db=-30.0,
            )
        else:
            raise ValueError(f"未知 preset={preset!r}，可选: natural, dry, pure_voc_ft")
        for k, v in overrides.items():
            setattr(base, k, v)
        return base


@dataclass
class SeparationResult:
    """内存分离结果（可直接喂给 RVC v2，无需落地临时文件）。"""

    clean_vocals: np.ndarray            # 最终纯净干声 [frames, C] @ output_sample_rate
    accompaniment: Optional[np.ndarray] # 纯净伴奏 [frames, 2] @ output_sample_rate
    raw_vocals: np.ndarray              # Stage 1 原始人声
    lead_vocals: np.ndarray             # Stage 2 去和声后主唱人声
    dry_vocals: np.ndarray              # Stage 3 去混响后干声
    backing_vocals: Optional[np.ndarray]
    reverb_stem: Optional[np.ndarray]
    sample_rate: int
    providers: Dict[str, List[str]] = field(default_factory=dict)
    timings_sec: Dict[str, float] = field(default_factory=dict)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.shape[0] == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    gcd = int(np.gcd(src_sr, dst_sr))
    up = dst_sr // gcd
    down = src_sr // gcd
    out = scipy.signal.resample_poly(audio.astype(np.float64), up, down, axis=0)
    return np.ascontiguousarray(out, dtype=np.float32)


def align_frames(audio: np.ndarray, target_frames: int) -> np.ndarray:
    cur = audio.shape[0]
    if cur == target_frames:
        return audio
    if cur > target_frames:
        return np.ascontiguousarray(audio[:target_frames], dtype=np.float32)
    pad = np.zeros((target_frames - cur, audio.shape[1]), dtype=np.float32)
    return np.concatenate([audio, pad], axis=0)


def ensure_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
    else:
        raise ValueError(f"不支持的音频维度: {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_audio_48k_stereo(path: str | Path) -> np.ndarray:
    """将常见音频格式（MP3/WAV/FLAC/M4A 等）解码为 48 kHz 立体声 float32 [frames, 2]。"""
    p = str(path)
    try:
        audio, sr = sf.read(p, dtype="float32", always_2d=True)
    except Exception:
        y, sr = librosa.load(p, sr=None, mono=False)
        if y.ndim == 1:
            audio = np.stack([y, y], axis=-1).astype(np.float32)
        else:
            audio = y.T.astype(np.float32)
    stereo = ensure_stereo_float32(audio)
    if int(sr) != INTERNAL_SAMPLE_RATE:
        stereo = resample_audio(stereo, int(sr), INTERNAL_SAMPLE_RATE)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def build_ort_providers(device: str = "auto", gpu_id: int = 0, gpu_mem_limit_mb: int = 0) -> List[Any]:
    """根据运行环境构造 ONNX Runtime Provider 优先级（PC 用 CPU，NVIDIA GPU 自动用 CUDA，支持显存硬上限）。"""
    available = ort.get_available_providers()
    mode = device.lower().strip()
    if mode == "cpu":
        return ["CPUExecutionProvider"]

    cuda_opts: Dict[str, Any] = {"device_id": int(gpu_id)}
    if gpu_mem_limit_mb and int(gpu_mem_limit_mb) > 0:
        cuda_opts["gpu_mem_limit"] = int(gpu_mem_limit_mb) * 1024 * 1024
        cuda_opts["arena_extend_strategy"] = "kSameAsRequested"

    if mode == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"当前环境未安装 onnxruntime-gpu 或未检测到 CUDA（可用 providers: {available}）"
            )
        return [
            ("CUDAExecutionProvider", cuda_opts),
            "CPUExecutionProvider",
        ]
    if mode == "dml":
        if "DmlExecutionProvider" in available:
            return [("DmlExecutionProvider", {"device_id": int(gpu_id)}), "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    # auto
    providers: List[Any] = []
    if "CUDAExecutionProvider" in available:
        providers.append(("CUDAExecutionProvider", cuda_opts))
    if "DmlExecutionProvider" in available:
        providers.append(("DmlExecutionProvider", {"device_id": int(gpu_id)}))
    providers.append("CPUExecutionProvider")
    return providers


def ensure_models(
    model_dir: str | Path,
    keys: Optional[List[str]] = None,
    verify_sha256: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Path]:
    """确保指定 MDX-Net ONNX 模型存在于本地；缺失时自动从 HuggingFace UVR 仓库下载并校验。"""
    import requests

    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = keys or list(BUILTIN_MODEL_SPECS.keys())
    paths: Dict[str, Path] = {}

    for k in selected:
        spec = BUILTIN_MODEL_SPECS[k]
        p = target_dir / spec.filename
        if not p.is_file():
            if not spec.download_url:
                raise FileNotFoundError(f"模型缺失且无下载地址: {p}")
            if progress_cb:
                progress_cb(f"正在下载 {spec.filename} ...")
            tmp = p.with_suffix(".onnx.part")
            with requests.get(spec.download_url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(p)

        if verify_sha256 and spec.sha256:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    h.update(blk)
            got = h.hexdigest()
            if got != spec.sha256:
                raise RuntimeError(f"模型校验失败 {p.name}: expected={spec.sha256}, got={got}")
        paths[k] = p
    return paths


class MdxOnnxRunner:
    """通用 UVR MDX-Net ONNX 推理器，精确匹配每款模型的 n_fft / dim_f / dim_t / compensate。"""

    def __init__(
        self,
        model_path: str | Path,
        spec: MdxModelSpec,
        device: str = "auto",
        gpu_id: int = 0,
        threads: int = 0,
        gpu_mem_limit_mb: int = 0,
    ) -> None:
        self.spec = spec
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"未找到分离模型 ONNX：{self.model_path}")

        self.dim_f = spec.dim_f
        self.dim_t = spec.dim_t
        self.n_fft = spec.n_fft
        self.hop_length = spec.hop_length
        self.compensate = spec.compensate
        self.zero_dc_bins = spec.zero_dc_bins
        self.model_sr = spec.sample_rate

        self.chunk_frames = self.hop_length * (self.dim_t - 1)
        self.trim = self.n_fft // 2
        self.gen_size = self.chunk_frames - 2 * self.trim
        self.n_bins = self.n_fft // 2 + 1
        self.pad_bins = self.n_bins - self.dim_f
        if self.pad_bins < 0:
            raise ValueError(f"模型参数异常: dim_f={self.dim_f} > n_fft//2+1={self.n_bins}")

        # Periodic Hann Window（与项目 stft.cpp / UVR 一致）
        self.window = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.n_fft, dtype=np.float64) / self.n_fft)
        ).astype(np.float32)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            opts.intra_op_num_threads = threads

        providers = build_ort_providers(device=device, gpu_id=gpu_id, gpu_mem_limit_mb=gpu_mem_limit_mb)
        try:
            self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        except Exception as exc:
            has_cuda_req = any((p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider" for p in providers)
            if device == "auto" and has_cuda_req:
                print(
                    f"[ORT_CUDA_WARN] CUDAExecutionProvider 初始化失败，已自动降级为 CPUExecutionProvider：{exc}",
                    flush=True,
                )
                self.session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            else:
                raise
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = self.session.get_providers()

    def _stft_forward(self, chunk: np.ndarray) -> np.ndarray:
        """chunk: [chunk_frames, 2] -> [1, 4, dim_f, dim_t]"""
        half = self.n_fft // 2
        padded = np.pad(chunk, ((half, half), (0, 0)), mode="constant")
        starts = np.arange(self.dim_t, dtype=np.int64) * self.hop_length
        idx = starts[:, None] + np.arange(self.n_fft, dtype=np.int64)[None, :]

        spec = np.empty((1, 4, self.dim_f, self.dim_t), dtype=np.float32)
        for c in range(2):
            frames = padded[idx, c] * self.window[None, :]
            freq = np.fft.rfft(frames, axis=1)[:, : self.dim_f].T
            spec[0, c * 2] = freq.real.astype(np.float32)
            spec[0, c * 2 + 1] = freq.imag.astype(np.float32)

        if self.zero_dc_bins > 0:
            spec[:, :, : self.zero_dc_bins, :] = 0.0
        return spec

    def _stft_inverse(self, spec: np.ndarray) -> np.ndarray:
        """spec: [1, 4, dim_f, dim_t] -> [chunk_frames, 2]"""
        total = (self.dim_t - 1) * self.hop_length + self.n_fft
        acc = np.zeros((total, 2), dtype=np.float64)
        env = np.zeros((total,), dtype=np.float64)
        win64 = self.window.astype(np.float64)
        win_sq = win64 * win64

        high_pad = np.zeros((self.dim_t, self.pad_bins), dtype=np.complex64)
        for c in range(2):
            re = spec[0, c * 2].T
            im = spec[0, c * 2 + 1].T
            full_freq = np.concatenate([re + 1j * im, high_pad], axis=1)
            time_frames = np.fft.irfft(full_freq, n=self.n_fft, axis=1) * win64[None, :]
            for t in range(self.dim_t):
                s = t * self.hop_length
                acc[s : s + self.n_fft, c] += time_frames[t]

        for t in range(self.dim_t):
            s = t * self.hop_length
            env[s : s + self.n_fft] += win_sq

        half = self.n_fft // 2
        denom = np.maximum(env[half : half + self.chunk_frames], 1e-8)[:, None]
        return (acc[half : half + self.chunk_frames] / denom).astype(np.float32)

    def _run_chunks_44k(
        self,
        mix44: np.ndarray,
        overlap: float = 0.5,
        denoise: bool = False,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        mix_frames = mix44.shape[0]
        if mix_frames == 0:
            return mix44.copy()

        ov = float(np.clip(overlap, 0.0, 0.75))
        pad = self.gen_size + self.trim - (mix_frames % self.gen_size)
        mixture_frames = self.trim + mix_frames + pad
        mixture = np.zeros((mixture_frames, 2), dtype=np.float32)
        mixture[self.trim : self.trim + mix_frames] = mix44

        step = int((1.0 - ov) * self.chunk_frames) if ov > 0.0 else (self.chunk_frames - self.n_fft)
        step = max(self.hop_length, step)

        accumulated = np.zeros((mixture_frames, 2), dtype=np.float64)
        divider = np.zeros((mixture_frames,), dtype=np.float64)

        starts = [s for s in range(0, mixture_frames, step) if s < self.trim + mix_frames]
        total_chunks = len(starts)
        for idx, start in enumerate(starts, 1):
            actual = min(self.chunk_frames, mixture_frames - start)
            chunk = np.zeros((self.chunk_frames, 2), dtype=np.float32)
            chunk[:actual] = mixture[start : start + actual]

            in_spec = self._stft_forward(chunk)
            out_spec = self.session.run([self.output_name], {self.input_name: in_spec})[0]
            wave = self._stft_inverse(out_spec)

            if denoise:
                in_neg = self._stft_forward(-chunk)
                out_neg = self.session.run([self.output_name], {self.input_name: in_neg})[0]
                wave = 0.5 * (wave - self._stft_inverse(out_neg))

            if ov > 0.0:
                w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(actual, dtype=np.float64) / actual)
            else:
                w = np.ones((actual,), dtype=np.float64)

            accumulated[start : start + actual] += wave[:actual].astype(np.float64) * w[:, None]
            divider[start : start + actual] += w

            if progress_cb:
                progress_cb(idx, total_chunks)

        denom = np.maximum(divider[self.trim : self.trim + mix_frames], 1e-8)[:, None]
        primary44 = (accumulated[self.trim : self.trim + mix_frames] / denom).astype(np.float32)
        return primary44

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        overlap: float = 0.5,
        denoise: bool = False,
        secondary_scale: float = 1.0,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        执行分离，返回与输入等采样率、等帧长的 `(primary, secondary)`：
        - `secondary = audio - primary * compensate * secondary_scale`
        """
        stereo = ensure_stereo_float32(audio)
        in_frames = stereo.shape[0]
        mix44 = resample_audio(stereo, sample_rate, self.model_sr)
        primary44 = self._run_chunks_44k(mix44, overlap=overlap, denoise=denoise, progress_cb=progress_cb)
        primary = align_frames(resample_audio(primary44, self.model_sr, sample_rate), in_frames)
        secondary = np.clip(
            stereo - primary * (self.compensate * float(secondary_scale)),
            -1.0,
            1.0,
        ).astype(np.float32)
        primary = np.clip(primary, -1.0, 1.0).astype(np.float32)
        return primary, secondary


def suppress_accomp_vocal_residual(
    accomp: np.ndarray,
    vocals: np.ndarray,
    sr: int,
    suppression_db: float = -12.0,
) -> np.ndarray:
    """伴奏轨中的中置人声残余维纳抑制（防止双轨混音时伴奏漏原唱）。"""
    n_frames = accomp.shape[0]
    if n_frames < 2048 or suppression_db >= -0.5:
        return accomp

    mid = 0.5 * (accomp[:, 0] + accomp[:, 1])
    side = 0.5 * (accomp[:, 0] - accomp[:, 1])
    vocal_mono = 0.5 * (vocals[:, 0] + vocals[:, 1])

    n_fft = 2048
    hop = 512
    win = scipy.signal.windows.hann(n_fft, sym=False)
    freqs, _, stft_m = scipy.signal.stft(mid, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, stft_s = scipy.signal.stft(side, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, stft_v = scipy.signal.stft(vocal_mono, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)

    eps = 1e-10
    mag_m = np.abs(stft_m).astype(np.float32)
    mag_s = np.abs(stft_s).astype(np.float32)
    mag_v = np.abs(stft_v).astype(np.float32)

    pow_m = mag_m * mag_m
    pow_s = mag_s * mag_s
    center_w = np.clip((pow_m / (pow_m + pow_s + eps) - 0.35) / 0.65, 0.0, 1.0)

    v_env = mag_v.copy()
    release_coeff = float(np.exp(-hop / (0.22 * sr)))
    attack_coeff = float(np.exp(-hop / (0.04 * sr)))
    for t in range(1, v_env.shape[1]):
        v_env[:, t] = np.maximum(v_env[:, t], v_env[:, t - 1] * release_coeff)
    for t in range(v_env.shape[1] - 2, -1, -1):
        v_env[:, t] = np.maximum(v_env[:, t], v_env[:, t + 1] * attack_coeff)
    pow_v_env = v_env * v_env

    frame_v_rms = np.sqrt(np.mean(mag_v * mag_v, axis=0) + eps)
    frame_v_db = 20.0 * np.log10(frame_v_rms + 1e-7)
    pause_weight = np.clip((-26.0 - frame_v_db) / 16.0, 0.0, 1.0)[None, :]

    band_w = np.zeros_like(freqs, dtype=np.float32)
    rise = (freqs >= 180.0) & (freqs < 260.0)
    full = (freqs >= 260.0) & (freqs <= 4200.0)
    fall = (freqs > 4200.0) & (freqs <= 5200.0)
    band_w[rise] = 0.5 - 0.5 * np.cos(np.pi * (freqs[rise] - 180.0) / 80.0)
    band_w[full] = 1.0
    band_w[fall] = 0.5 + 0.5 * np.cos(np.pi * (freqs[fall] - 4200.0) / 1000.0)
    band_w = band_w[:, None]

    alpha = 0.65 + 0.50 * pause_weight
    vocal_ratio = pow_v_env / (pow_m + pow_v_env + eps)
    gain_floor = float(10.0 ** (suppression_db / 20.0))
    raw_gain = 1.0 - band_w * center_w * np.clip(alpha * vocal_ratio, 0.0, 1.0 - gain_floor)
    raw_gain = np.clip(raw_gain, gain_floor, 1.0).astype(np.float32)

    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    smooth_gain = np.clip(scipy.signal.convolve2d(raw_gain, kernel, mode="same", boundary="symm"), gain_floor, 1.0)

    _, mid_clean = scipy.signal.istft(stft_m * smooth_gain, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
    mid_clean = align_frames(mid_clean[:, None].astype(np.float32), n_frames)[:, 0]
    out = np.stack([mid_clean + side, mid_clean - side], axis=-1).astype(np.float32)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def condition_clean_vocals(
    vocals: np.ndarray,
    sr: int,
    highpass_hz: float = 80.0,
    center_focus_strength: float = 0.75,
    gate_threshold_db: float = -40.0,
    gate_floor_db: float = -36.0,
    lookahead_ms: float = 18.0,
    hold_ms: float = 80.0,
    release_ms: float = 180.0,
) -> np.ndarray:
    """
    RVC v2 专用干声收尾清洗：
    1. 80Hz 四阶零相位高通：滤除低频嗡鸣、喷麦与贝斯泄漏；
    2. 尾音期自适应中置聚焦：当拖音结束、立体声 Side（宽声场混响/合声残余）相对增强时平滑压低 Side；
    3. Lookahead 平滑向下扩展静音门控：完整保留主唱“字头”和自然尾音衰减，把低于门限的
       弱鼻音/气噪/分离残余平滑压下，防止 RVC v2 在句尾把微弱残余放大成电音怪声。
    """
    stereo = ensure_stereo_float32(vocals)
    n_frames = stereo.shape[0]
    if n_frames == 0:
        return stereo

    work = stereo.astype(np.float64)

    # 1. 高通滤波
    if highpass_hz > 10.0 and n_frames > 32:
        sos = scipy.signal.butter(4, min(highpass_hz, 0.45 * sr), btype="highpass", fs=sr, output="sos")
        work[:, 0] = scipy.signal.sosfiltfilt(sos, work[:, 0])
        work[:, 1] = scipy.signal.sosfiltfilt(sos, work[:, 1])

    # 2. 基于 10ms 帧包络计算 Side 抑制与 Lookahead Gate
    hop = max(1, int(round(0.010 * sr)))
    win = max(hop * 2, int(round(0.030 * sr)))
    pad = win // 2

    mid = 0.5 * (work[:, 0] + work[:, 1])
    side = 0.5 * (work[:, 0] - work[:, 1])

    def _frame_rms(sig: np.ndarray) -> np.ndarray:
        padded = np.pad(sig, (pad, pad), mode="reflect")
        cs = np.concatenate([[0.0], np.cumsum(padded * padded)])
        starts = np.arange(0, n_frames, hop)
        ends = np.minimum(starts + win, padded.size)
        lengths = np.maximum(ends - starts, 1)
        return np.sqrt(np.maximum(cs[ends] - cs[starts], 0.0) / lengths + 1e-16)

    mid_rms = _frame_rms(mid)
    side_rms = _frame_rms(side)
    n_hops = mid_rms.size

    # 自适应 Side 抑制：仅在主唱收尾衰减期（<-32dB）或宽声场反超时柔和收窄，不影响正常唱歌立体声空气感
    if center_focus_strength > 0.0:
        mid_db = 20.0 * np.log10(mid_rms + 1e-8)
        ms_ratio_db = 20.0 * np.log10((mid_rms + 1e-8) / (side_rms + 1e-8))
        weak_mask = np.clip((-32.0 - mid_db) / 12.0, 0.0, 1.0)
        wide_mask = np.clip((6.0 - ms_ratio_db) / 10.0, 0.0, 1.0)
        side_atten = 1.0 - float(np.clip(center_focus_strength, 0.0, 1.0)) * np.maximum(weak_mask * 0.7, wide_mask)
        side_atten = scipy.signal.medfilt(side_atten, kernel_size=3 if n_hops >= 3 else 1)
        hop_centers = np.minimum(np.arange(n_hops, dtype=np.float64) * hop + hop * 0.5, n_frames - 1)
        side_gain_sample = np.interp(np.arange(n_frames, dtype=np.float64), hop_centers, side_atten)
        side = side * side_gain_sample
        work[:, 0] = mid + side
        work[:, 1] = mid - side

    # 3. Lookahead 平滑噪声门控（以能量更高的中置/立体声 RMS 驱动）
    if gate_threshold_db > -100.0:
        env_rms = np.maximum(mid_rms, 0.5 * (np.abs(mid_rms) + np.sqrt(0.5 * (mid_rms ** 2 + side_rms ** 2))))
        thresh = 10.0 ** (gate_threshold_db / 20.0)
        soft_low = thresh * 0.40  # 约低 8dB 进入过渡膝部
        floor_lin = 10.0 ** (gate_floor_db / 20.0)

        # Lookahead: 向前窥视 lookahead_frames 帧防止切掉字头起音
        look_frames = max(1, int(round(lookahead_ms / 10.0)))
        hold_frames = max(1, int(round(hold_ms / 10.0)))
        rel_frames = max(1, int(round(release_ms / 10.0)))

        # 局部未来最大值（保护句首气口和爆破音）
        future_env = env_rms.copy()
        for k in range(1, look_frames + 1):
            shifted = np.empty_like(env_rms)
            shifted[:-k] = env_rms[k:]
            shifted[-k:] = env_rms[-1]
            future_env = np.maximum(future_env, shifted)

        raw_open = np.clip((future_env - soft_low) / max(thresh - soft_low, 1e-9), 0.0, 1.0)
        # Keep-open hold + 平滑 release
        smoothed = np.empty_like(raw_open)
        hold_left = 0
        cur_gain = float(raw_open[0]) if n_hops > 0 else 1.0
        attack_coeff = 1.0 - float(np.exp(-1.0 / max(look_frames * 0.6, 1.0)))
        release_coeff = 1.0 - float(np.exp(-1.0 / max(rel_frames * 0.45, 1.0)))

        for i in range(n_hops):
            target = float(raw_open[i])
            if target >= 0.99:
                hold_left = hold_frames
            elif hold_left > 0 and target < cur_gain:
                hold_left -= 1
                target = max(target, cur_gain)

            if target > cur_gain:
                cur_gain += (target - cur_gain) * attack_coeff
            else:
                cur_gain += (target - cur_gain) * release_coeff
            smoothed[i] = cur_gain

        gate_frames = floor_lin + (1.0 - floor_lin) * smoothed
        hop_centers = np.minimum(np.arange(n_hops, dtype=np.float64) * hop + hop * 0.5, n_frames - 1)
        sample_gate = np.interp(np.arange(n_frames, dtype=np.float64), hop_centers, gate_frames)
        work *= sample_gate[:, None]

    peak = float(np.max(np.abs(work)))
    if peak > 0.99:
        work *= 0.99 / peak
    return np.ascontiguousarray(work.astype(np.float32))


def apply_adaptive_dereverb(
    vocals: np.ndarray,
    dry_full: np.ndarray,
    sr: int,
    body_strength: float = 0.10,
    tail_strength: float = 1.0,
    active_db: float = -28.0,
    tail_db: float = -40.0,
) -> np.ndarray:
    """
    包络自适应混合去混响（防止全程 100% 反减产生频谱空洞与机器声质感）：
    - 正唱主音体（env >= active_db）：以 body_strength（默认 0.10）混合干声，保留 90% 原始音色肉感；
    - 拖音衰减与句尾（env <= tail_db）：平滑切到 tail_strength（默认 1.0），把混响尾巴剥干净。
    """
    n_frames = vocals.shape[0]
    if n_frames == 0:
        return vocals
    hop = max(1, int(round(0.010 * sr)))
    win = max(hop * 2, int(round(0.030 * sr)))
    pad = win // 2
    mid = 0.5 * (vocals[:, 0].astype(np.float64) + vocals[:, 1].astype(np.float64))
    padded = np.pad(mid, (pad, pad), mode="reflect")
    cs = np.concatenate([[0.0], np.cumsum(padded * padded)])
    starts = np.arange(0, n_frames, hop)
    ends = np.minimum(starts + win, padded.size)
    lengths = np.maximum(ends - starts, 1)
    rms = np.sqrt(np.maximum(cs[ends] - cs[starts], 0.0) / lengths + 1e-16)

    # 快速响应字头起音，慢速释放跟随拖音
    env = np.empty_like(rms)
    cur = float(rms[0])
    att = 1.0 - float(np.exp(-0.010 / 0.015))
    rel = 1.0 - float(np.exp(-0.010 / 0.140))
    for i in range(rms.size):
        v = float(rms[i])
        cur += (v - cur) * (att if v > cur else rel)
        env[i] = cur

    env_db = 20.0 * np.log10(env + 1e-8)
    span = max(active_db - tail_db, 1.0)
    # t=0 表示正唱段，t=1 表示衰减/句尾
    t = np.clip((active_db - env_db) / span, 0.0, 1.0)
    t_smooth = 0.5 - 0.5 * np.cos(np.pi * t)
    alpha_frames = float(body_strength) + (float(tail_strength) - float(body_strength)) * t_smooth
    hop_centers = np.minimum(np.arange(rms.size, dtype=np.float64) * hop + hop * 0.5, n_frames - 1)
    alpha = np.interp(np.arange(n_frames, dtype=np.float64), hop_centers, alpha_frames).astype(np.float32)[:, None]

    out = vocals * (1.0 - alpha) + dry_full * alpha
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


class CleanVocalSeparator:
    """
    多阶段纯净人声分离引擎（支持预加载常驻，适配 PC CPU 与 NVIDIA GPU API 服务）。

    用法示例：
        sep = CleanVocalSeparator(model_dir="models/separation", device="auto", preload=True)
        res = sep.separate_file("input.mp3", output_dir="out")
    """

    def __init__(
        self,
        model_dir: str | Path = "models/separation",
        device: str = "auto",
        gpu_id: int = 0,
        threads: int = 0,
        auto_download: bool = False,
        preload: bool = False,
        gpu_mem_limit_mb: int = 0,
        release_after_stage: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.gpu_id = gpu_id
        self.threads = threads if threads > 0 else max(1, min(8, (os.cpu_count() or 4) // 2))
        self.auto_download = auto_download
        self.gpu_mem_limit_mb = max(0, int(gpu_mem_limit_mb))
        self.release_after_stage = bool(release_after_stage)
        self._runners: Dict[str, MdxOnnxRunner] = {}
        self._lock = threading.Lock()

        if preload:
            self.preload_models()

    def release_model(self, key: str) -> None:
        with self._lock:
            runner = self._runners.pop(key, None)
        if runner is not None:
            del runner
            gc.collect()

    def release_all(self) -> None:
        with self._lock:
            keys = list(self._runners.keys())
            self._runners.clear()
        if keys:
            gc.collect()

    def _get_runner(self, key: str) -> MdxOnnxRunner:
        if key in self._runners:
            return self._runners[key]
        with self._lock:
            if key in self._runners:
                return self._runners[key]
            spec = BUILTIN_MODEL_SPECS[key]
            path = self.model_dir / spec.filename
            if not path.is_file():
                if not self.auto_download:
                    raise FileNotFoundError(
                        f"缺少模型 {path}。请将分离 ONNX 模型放入 {self.model_dir} 或设置 auto_download=True"
                    )
                ensure_models(self.model_dir, keys=[key])
            runner = MdxOnnxRunner(
                model_path=path,
                spec=spec,
                device=self.device,
                gpu_id=self.gpu_id,
                threads=self.threads,
                gpu_mem_limit_mb=self.gpu_mem_limit_mb,
            )
            self._runners[key] = runner
            return runner

    def preload_models(self, keys: Optional[List[str]] = None) -> Dict[str, List[str]]:
        """预先加载所需模型至内存/显存，返回各模型生效的 ExecutionProvider。"""
        selected = keys or ["voc_ft", "inst_hq3", "kara_2", "reverb_hq"]
        if self.auto_download:
            ensure_models(self.model_dir, keys=selected)
        out: Dict[str, List[str]] = {}
        for k in selected:
            path = self.model_dir / BUILTIN_MODEL_SPECS[k].filename
            if path.is_file() or self.auto_download:
                out[k] = self._get_runner(k).active_providers
        return out

    def separate_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        config: Optional[CleanSeparationConfig] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> SeparationResult:
        """
        对内存中的音频数组执行多阶段纯净人声分离。
        入参支持单声道或立体声 numpy 数组，返回等帧长的 `SeparationResult`。
        """
        cfg = config or CleanSeparationConfig()
        timings: Dict[str, float] = {}
        providers: Dict[str, List[str]] = {}

        t_total = time.perf_counter()
        stereo_in = ensure_stereo_float32(audio)
        in_frames = stereo_in.shape[0]
        if int(sample_rate) != INTERNAL_SAMPLE_RATE:
            work_48k = resample_audio(stereo_in, int(sample_rate), INTERNAL_SAMPLE_RATE)
        else:
            work_48k = stereo_in

        # Stage 1: 提取初始人声 & 可选伴奏
        if progress_cb:
            progress_cb("[Stage 1/4] 提取初始人声与伴奏...")
        t0 = time.perf_counter()

        raw_vocals_48k: Optional[np.ndarray] = None
        accomp_48k: Optional[np.ndarray] = None

        voc_ft_exists = (self.model_dir / BUILTIN_MODEL_SPECS["voc_ft"].filename).is_file() or self.auto_download
        if cfg.use_voc_ft and voc_ft_exists:
            r_voc = self._get_runner("voc_ft")
            providers["voc_ft"] = r_voc.active_providers
            raw_vocals_48k, mix_minus_voc = r_voc.separate(
                work_48k, INTERNAL_SAMPLE_RATE, overlap=cfg.overlap, denoise=cfg.denoise_mdx
            )
            if self.release_after_stage:
                del r_voc
                self.release_model("voc_ft")
            if not cfg.extract_accompaniment:
                accomp_48k = None
            elif (self.model_dir / BUILTIN_MODEL_SPECS["inst_hq3"].filename).is_file() or self.auto_download:
                r_inst = self._get_runner("inst_hq3")
                providers["inst_hq3"] = r_inst.active_providers
                accomp_48k, _ = r_inst.separate(
                    work_48k, INTERNAL_SAMPLE_RATE, overlap=cfg.overlap, denoise=cfg.denoise_mdx
                )
                if self.release_after_stage:
                    del r_inst
                    self.release_model("inst_hq3")
            else:
                accomp_48k = mix_minus_voc
        else:
            r_inst = self._get_runner("inst_hq3")
            providers["inst_hq3"] = r_inst.active_providers
            accomp_48k, raw_vocals_48k = r_inst.separate(
                work_48k, INTERNAL_SAMPLE_RATE, overlap=cfg.overlap, denoise=cfg.denoise_mdx
            )
            if self.release_after_stage:
                del r_inst
                self.release_model("inst_hq3")

        if accomp_48k is not None and cfg.accomp_residual_suppression_db < -0.5:
            accomp_48k = suppress_accomp_vocal_residual(
                accomp_48k,
                raw_vocals_48k,
                sr=INTERNAL_SAMPLE_RATE,
                suppression_db=cfg.accomp_residual_suppression_db,
            )
        timings["stage1_vocals_accomp"] = time.perf_counter() - t0

        # Stage 2: 剥离和声 / 合唱，仅保留主唱 (KARA_2)
        lead_vocals_48k = raw_vocals_48k
        backing_48k: Optional[np.ndarray] = None
        if cfg.use_karaoke:
            if progress_cb:
                progress_cb("[Stage 2/4] 剥离和声/合唱，提取主唱干声...")
            t0 = time.perf_counter()
            r_kara = self._get_runner("kara_2")
            providers["kara_2"] = r_kara.active_providers
            backing_48k, lead_vocals_48k = r_kara.separate(
                raw_vocals_48k,
                INTERNAL_SAMPLE_RATE,
                overlap=cfg.overlap,
                denoise=cfg.denoise_mdx,
                secondary_scale=cfg.karaoke_strength,
            )
            if self.release_after_stage:
                del r_kara
                self.release_model("kara_2")
            timings["stage2_karaoke"] = time.perf_counter() - t0

        # Stage 3: 去混响，剥离长拖音尾音大厅混响 (Reverb_HQ)
        dry_vocals_48k = lead_vocals_48k
        reverb_48k: Optional[np.ndarray] = None
        if cfg.use_dereverb:
            if progress_cb:
                progress_cb("[Stage 3/4] 去除长拖音混响尾音...")
            t0 = time.perf_counter()
            r_rev = self._get_runner("reverb_hq")
            providers["reverb_hq"] = r_rev.active_providers
            reverb_48k, dry_full_48k = r_rev.separate(
                lead_vocals_48k,
                INTERNAL_SAMPLE_RATE,
                overlap=cfg.overlap,
                denoise=cfg.denoise_mdx,
                secondary_scale=cfg.dereverb_strength,
            )
            if self.release_after_stage:
                del r_rev
                self.release_model("reverb_hq")
            if cfg.dereverb_adaptive:
                dry_vocals_48k = apply_adaptive_dereverb(
                    lead_vocals_48k,
                    dry_full_48k,
                    sr=INTERNAL_SAMPLE_RATE,
                    body_strength=cfg.dereverb_body_strength,
                    tail_strength=cfg.dereverb_tail_strength,
                    active_db=cfg.dereverb_active_db,
                    tail_db=cfg.dereverb_tail_db,
                )
            else:
                dry_vocals_48k = dry_full_48k
            timings["stage3_dereverb"] = time.perf_counter() - t0

        # Stage 4: RVC 友好型干声 DSP 调理（高通 + 尾音居中聚焦 + Lookahead 软门控）
        clean_vocals_48k = dry_vocals_48k
        if cfg.use_dsp_cleanup:
            if progress_cb:
                progress_cb("[Stage 4/4] 执行高通/尾音居中/Lookahead 静音门控清洗...")
            t0 = time.perf_counter()
            clean_vocals_48k = condition_clean_vocals(
                dry_vocals_48k,
                sr=INTERNAL_SAMPLE_RATE,
                highpass_hz=cfg.highpass_hz,
                center_focus_strength=cfg.center_focus_strength,
                gate_threshold_db=cfg.gate_threshold_db,
                gate_floor_db=cfg.gate_floor_db,
                lookahead_ms=cfg.gate_lookahead_ms,
                hold_ms=cfg.gate_hold_ms,
                release_ms=cfg.gate_release_ms,
            )
            timings["stage4_dsp"] = time.perf_counter() - t0

        def _format_out(arr48: Optional[np.ndarray], mono: bool = False) -> Optional[np.ndarray]:
            if arr48 is None:
                return None
            out = arr48
            if cfg.output_sample_rate != INTERNAL_SAMPLE_RATE:
                out = resample_audio(out, INTERNAL_SAMPLE_RATE, cfg.output_sample_rate)
            else:
                out = align_frames(out, in_frames) if int(sample_rate) == INTERNAL_SAMPLE_RATE else out
            if mono:
                return np.ascontiguousarray(0.5 * (out[:, 0] + out[:, 1]), dtype=np.float32)
            return out

        timings["total"] = time.perf_counter() - t_total
        return SeparationResult(
            clean_vocals=_format_out(clean_vocals_48k, mono=cfg.output_mono),  # type: ignore[arg-type]
            accompaniment=_format_out(accomp_48k, mono=False),
            raw_vocals=_format_out(raw_vocals_48k, mono=False),                # type: ignore[arg-type]
            lead_vocals=_format_out(lead_vocals_48k, mono=False),              # type: ignore[arg-type]
            dry_vocals=_format_out(dry_vocals_48k, mono=False),                # type: ignore[arg-type]
            backing_vocals=_format_out(backing_48k, mono=False),
            reverb_stem=_format_out(reverb_48k, mono=False),
            sample_rate=cfg.output_sample_rate,
            providers=providers,
            timings_sec=timings,
        )

    def separate_file(
        self,
        input_path: str | Path,
        output_dir: Optional[str | Path] = None,
        config: Optional[CleanSeparationConfig] = None,
        save_intermediates: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[SeparationResult, Dict[str, Path]]:
        """分离本地音频文件并写出无损 FLOAT WAV 文件，返回 `(SeparationResult, saved_paths)`。"""
        src = Path(input_path)
        audio_48k = load_audio_48k_stereo(src)
        res = self.separate_audio(audio_48k, INTERNAL_SAMPLE_RATE, config=config, progress_cb=progress_cb)

        out_root = Path(output_dir) if output_dir else src.parent
        out_root.mkdir(parents=True, exist_ok=True)
        stem = src.stem

        saved: Dict[str, Path] = {}
        clean_path = out_root / f"{stem}_clean_vocals.wav"
        sf.write(str(clean_path), res.clean_vocals, res.sample_rate, subtype="FLOAT")
        saved["clean_vocals"] = clean_path

        if res.accompaniment is not None:
            accomp_path = out_root / f"{stem}_accompaniment.wav"
            sf.write(str(accomp_path), res.accompaniment, res.sample_rate, subtype="FLOAT")
            saved["accompaniment"] = accomp_path

        if save_intermediates:
            pairs = [
                ("raw_vocals", f"{stem}_stage1_raw_vocals.wav", res.raw_vocals),
                ("lead_vocals", f"{stem}_stage2_lead_vocals.wav", res.lead_vocals),
                ("dry_vocals", f"{stem}_stage3_dry_vocals.wav", res.dry_vocals),
                ("backing_vocals", f"{stem}_discard_backing.wav", res.backing_vocals),
                ("reverb_stem", f"{stem}_discard_reverb.wav", res.reverb_stem),
            ]
            for key, fname, arr in pairs:
                if arr is not None:
                    p = out_root / fname
                    sf.write(str(p), arr, res.sample_rate, subtype="FLOAT")
                    saved[key] = p

        return res, saved


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="歌灵 VocalGenie · 多阶段纯净人声分离模块（适配 RVC v2）")
    p.add_argument("--input", "-i", type=Path, help="输入音频路径（MP3/WAV/FLAC/M4A 等）")
    p.add_argument("--output-dir", "-o", type=Path, default=None, help="输出目录（默认同输入文件目录）")
    p.add_argument("--model-dir", "-m", type=Path, default=Path("models/separation"), help="分离模型目录")
    p.add_argument("--device", choices=["auto", "cuda", "dml", "cpu"], default="auto", help="推理后端（默认自动）")
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA/DML 设备索引")
    p.add_argument("--threads", type=int, default=0, help="CPU 推理线程数（0 为自动）")
    p.add_argument("--overlap", type=float, default=0.5, help="MDX 滑窗重叠率（默认 0.5）")
    p.add_argument(
        "--preset",
        choices=["natural", "dry", "pure_voc_ft"],
        default="natural",
        help="预设策略：natural(默认高还原+句尾去混响) / dry(全程强干声) / pure_voc_ft(纯主模型保真)",
    )
    p.add_argument("--denoise-mdx", action="store_true", help="开启正反相二次推理降噪（耗时翻倍）")
    p.add_argument("--no-karaoke", action="store_true", help="关闭 Stage 2 去和声/合唱（KARA_2）")
    p.add_argument("--no-dereverb", action="store_true", help="关闭 Stage 3 去混响（Reverb_HQ）")
    p.add_argument("--no-accomp", action="store_true", help="只提取纯净干声，跳过单独提取伴奏以提速")
    p.add_argument("--no-dsp", action="store_true", help="关闭 Stage 4 高通/居中/门控后处理")
    p.add_argument("--gate-db", type=float, default=None, help="覆盖句尾静音门控阈值 dBFS（默认按预设，<= -100 关闭）")
    p.add_argument("--gate-floor-db", type=float, default=None, help="覆盖门控抑制地板 dB（默认按预设）")
    p.add_argument("--center-focus", type=float, default=None, help="覆盖弱信号期立体声旁路残余抑制 0~1")
    p.add_argument("--save-intermediates", action="store_true", help="保存 Stage1~3 中间对比音轨")
    p.add_argument("--mono", action="store_true", help="输出单声道纯净人声（直接匹配 RVC）")
    p.add_argument("--download-models", action="store_true", help="仅下载并校验全部 4 个分离 ONNX 模型")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.download_models:
        paths = ensure_models(args.model_dir, progress_cb=print)
        for k, v in paths.items():
            print(f"[OK] {k}: {v}")
        if not args.input:
            return 0

    if not args.input or not args.input.is_file():
        print("请通过 --input 指定有效的音频文件，或加 --download-models 仅下载模型。")
        return 1

    cfg = CleanSeparationConfig.from_preset(
        args.preset,
        extract_accompaniment=not args.no_accomp,
        use_dsp_cleanup=not args.no_dsp,
        overlap=args.overlap,
        denoise_mdx=args.denoise_mdx,
        output_mono=args.mono,
    )
    if args.no_karaoke:
        cfg.use_karaoke = False
    if args.no_dereverb:
        cfg.use_dereverb = False
    if args.gate_db is not None:
        cfg.gate_threshold_db = args.gate_db
    if args.gate_floor_db is not None:
        cfg.gate_floor_db = args.gate_floor_db
    if args.center_focus is not None:
        cfg.center_focus_strength = args.center_focus
    sep = CleanVocalSeparator(
        model_dir=args.model_dir,
        device=args.device,
        gpu_id=args.gpu_id,
        threads=args.threads,
        auto_download=True,
    )
    res, saved = sep.separate_file(
        args.input,
        output_dir=args.output_dir,
        config=cfg,
        save_intermediates=args.save_intermediates,
        progress_cb=print,
    )
    print("Providers:", res.providers)
    print("耗时 (s):", {k: round(v, 2) for k, v in res.timings_sec.items()})
    for k, p in saved.items():
        print(f"  {k}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
