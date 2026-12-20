# -*- coding: utf-8 -*-
"""
歌灵 VocalGenie · RoFormer 多阶段纯净人声分离模块（BS-RoFormer + Mel-Band-RoFormer）
====================================================================================

与现有 MDX-Net ONNX 引擎（song_separator.py）完全独立并存，通过后台 `separatorEngine`
参数按需切换，绝不影响老引擎与历史资产：

  Stage 1: BS-RoFormer (ep_368 SDR 12.96 / ep_317 SDR 12.98) -> 提取初始人声 + 纯净伴奏
  Stage 2: Mel-Band-RoFormer Karaoke (aufr33_viperx SDR 10.20) -> 剥离和声/合唱（可选）
  Stage 3: Mel-Band-RoFormer Dereverb (anvuew 18.805 温和 / 19.173 激进) -> 去除混响（可选）
  Stage 4: 48kHz 轻量 DSP 调理（高通 65Hz + 温和 Lookahead 静音门控，可选）

特性：
- 复用 myrvc 内置 `tools/pymss` 运行库与 `assets/pymss_weights/` 权重目录（与 WebUI 共享权重不重复存）
- 全程仅在入口 48k→44.1k、出口 44.1k→48k 各重采样 1 次，3 个神经网络阶段原生 44.1kHz 串联
- 每阶段推理完立刻关闭模型、清空 CUDA 缓存，单卡显存峰值可控（A100 约 3~5 GB）
- 输出与 `song_separator.SeparationResult` 100% 同构，下游 .vgfeat / LRC / R2 零改动
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from compute_agent.song_separator import (
    INTERNAL_SAMPLE_RATE,
    SeparationResult,
    align_frames,
    condition_clean_vocals,
    load_audio_48k_stereo,
    resample_audio,
)

logger = logging.getLogger(__name__)

ROFORMER_SAMPLE_RATE = 44100
DEFAULT_CHUNK_SIZE = 352800

_MS_BASE_URL = "https://www.modelscope.cn/models/baicai1145/pymss/resolve/master"
_HF_MIRROR_BASE_URL = "https://hf-mirror.com/baicai1145/pymss/resolve/main"
_HF_BASE_URL = "https://huggingface.co/baicai1145/pymss/resolve/main"


@dataclass(frozen=True)
class RoformerModelSpec:
    key: str
    label: str
    model_type: str
    model_file: str
    config_file: str
    desired_stem: str
    secondary_stem: str
    batch_size: int
    overlap_size: int
    catalog_relpath: str
    expected_size_bytes: int


ROFORMER_MODEL_SPECS: Dict[str, RoformerModelSpec] = {
    "vocals_ep368": RoformerModelSpec(
        key="vocals_ep368",
        label="BS-RoFormer ep_368 (去伴奏·推荐)",
        model_type="bs_roformer",
        model_file="model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        config_file="model_bs_roformer_ep_368_sdr_12.9628.yaml",
        desired_stem="vocals",
        secondary_stem="instrumental",
        batch_size=1,
        overlap_size=264600,
        catalog_relpath="vocal/vocal_extraction/model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        expected_size_bytes=639324221,
    ),
    "vocals_ep317": RoformerModelSpec(
        key="vocals_ep317",
        label="BS-RoFormer ep_317 (去伴奏·激进)",
        model_type="bs_roformer",
        model_file="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        config_file="model_bs_roformer_ep_317_sdr_12.9755.yaml",
        desired_stem="vocals",
        secondary_stem="other",
        batch_size=4,
        overlap_size=176400,
        catalog_relpath="vocal/vocal_extraction/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        expected_size_bytes=639324221,
    ),
    "karaoke": RoformerModelSpec(
        key="karaoke",
        label="Mel-Band-RoFormer Karaoke (去和声)",
        model_type="mel_band_roformer",
        model_file="model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        config_file="config_mel_band_roformer_karaoke.yaml",
        desired_stem="karaoke",
        secondary_stem="other",
        batch_size=1,
        overlap_size=264600,
        catalog_relpath="karaoke/model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        expected_size_bytes=913103249,
    ),
    "dereverb_less": RoformerModelSpec(
        key="dereverb_less",
        label="Mel-Band-RoFormer Dereverb (去混响·温和 18.805)",
        model_type="mel_band_roformer",
        model_file="dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        config_file="dereverb_mel_band_roformer_anvuew.yaml",
        desired_stem="noreverb",
        secondary_stem="reverb",
        batch_size=1,
        overlap_size=176400,
        catalog_relpath="reverb_echo_control/dereverb/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        expected_size_bytes=913097270,
    ),
    "dereverb_aggr": RoformerModelSpec(
        key="dereverb_aggr",
        label="Mel-Band-RoFormer Dereverb (去混响·激进 19.173)",
        model_type="mel_band_roformer",
        model_file="dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        config_file="dereverb_mel_band_roformer_anvuew.yaml",
        desired_stem="noreverb",
        secondary_stem="reverb",
        batch_size=1,
        overlap_size=176400,
        catalog_relpath="reverb_echo_control/dereverb/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        expected_size_bytes=913097270,
    ),
}

DEFAULT_ROFORMER_KEYS = ("vocals_ep368", "dereverb_less")


@dataclass
class RoformerSeparationConfig:
    """RoFormer 多阶段分离配置（经实测默认关闭去和声，仅跑 BS-RoFormer + 温和去混响，零吞字且省 30% 耗时）。"""

    vocal_model: str = "ep_368"             # "ep_368" | "ep_317"
    use_karaoke: bool = False               # Stage 2 Mel-Band-RoFormer Karaoke 去和声（易误吞宽声场合唱，默认关闭）
    use_dereverb: bool = True               # Stage 3 Mel-Band-RoFormer Dereverb 去混响
    dereverb_mode: str = "less_aggressive"  # "less_aggressive" (18.805) | "aggressive" (19.173)
    dereverb_strength: float = 1.0          # 去混响混合比例 0.0~1.0 (1.0=全用去混响结果)
    use_dsp_cleanup: bool = True            # Stage 4 轻量高通 + Lookahead 门控

    # 推理调优
    use_amp: bool = True                    # CUDA 下自动开启 FP16 混合精度加速
    overlap_override: Optional[int] = None  # 可选覆盖 overlap_size（例如 CPU 测试时降低重叠提速）

    # Stage 4 轻量 DSP 参数（RoFormer 产物本身极干净，默认比 MDX 更柔和）
    highpass_hz: float = 65.0
    center_focus_strength: float = 0.15
    gate_threshold_db: float = -42.0
    gate_floor_db: float = -32.0
    gate_lookahead_ms: float = 18.0
    gate_hold_ms: float = 85.0
    gate_release_ms: float = 200.0

    output_sample_rate: int = INTERNAL_SAMPLE_RATE
    output_mono: bool = False

    def required_spec_keys(self) -> List[str]:
        keys = ["vocals_ep317" if self.vocal_model == "ep_317" else "vocals_ep368"]
        if self.use_karaoke:
            keys.append("karaoke")
        if self.use_dereverb:
            keys.append("dereverb_aggr" if self.dereverb_mode == "aggressive" else "dereverb_less")
        return keys

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]] = None) -> "RoformerSeparationConfig":
        d = cfg or {}
        vocal_model = str(d.get("roformerVocalModel", d.get("vocal_model", "ep_368")) or "ep_368").strip().lower()
        if vocal_model not in ("ep_368", "ep_317"):
            vocal_model = "ep_368"
        dereverb_mode = str(
            d.get("roformerDereverbMode", d.get("dereverb_mode", "less_aggressive")) or "less_aggressive"
        ).strip().lower()
        if dereverb_mode not in ("less_aggressive", "aggressive"):
            dereverb_mode = "less_aggressive"
        dereverb_strength = max(
            0.0,
            min(1.0, float(d.get("roformerDereverbStrength", d.get("dereverb_strength", 1.0)))),
        )
        gate_db = max(-60.0, min(-20.0, float(d.get("mdxGateDb", d.get("gate_threshold_db", -42.0)))))
        return cls(
            vocal_model=vocal_model,
            use_karaoke=bool(d.get("useKaraoke", d.get("use_karaoke", False))),
            use_dereverb=bool(d.get("useDereverb", d.get("use_dereverb", True))),
            dereverb_mode=dereverb_mode,
            dereverb_strength=dereverb_strength,
            gate_threshold_db=gate_db,
        )


def _ensure_pymss_on_path(repo_root: Path) -> None:
    tools_dir = str((Path(repo_root).resolve() / "tools"))
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)


def _resolve_weights_dir(repo_root: Path) -> Path:
    env_dir = os.environ.get("weight_pymss_root", "").strip()
    if env_dir:
        p = Path(env_dir)
        return p if p.is_absolute() else (Path(repo_root).resolve() / p)
    return Path(repo_root).resolve() / "assets" / "pymss_weights"


def _load_catalog_relpaths(repo_root: Path) -> Dict[str, Tuple[str, int]]:
    """读取 pymss model_catalog.json 中的精确 relpath 与 size_bytes。"""
    cat_path = Path(repo_root).resolve() / "tools" / "pymss" / "resources" / "model_catalog.json"
    if not cat_path.is_file():
        return {}
    try:
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        out: Dict[str, Tuple[str, int]] = {}
        for item in data.get("models", []):
            name = item.get("name")
            rel = item.get("relpath")
            sz = int(item.get("size_bytes") or 0)
            if name and rel:
                out[name] = (rel, sz)
        return out
    except Exception:
        return {}


def check_roformer_models_status(
    repo_root: Path,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """检查 RoFormer 权重与配置是否就绪（不阻断老 MDX-Net 引擎）。"""
    weights_dir = _resolve_weights_dir(repo_root)
    rcfg = RoformerSeparationConfig.from_dict(cfg) if cfg is not None else RoformerSeparationConfig()
    required_keys = rcfg.required_spec_keys()

    missing_required: List[str] = []
    models_detail: Dict[str, Dict[str, Any]] = {}
    for key, spec in ROFORMER_MODEL_SPECS.items():
        ckpt_path = weights_dir / spec.model_file
        yaml_path = weights_dir / spec.config_file
        ckpt_ok = ckpt_path.is_file() and ckpt_path.stat().st_size > 1_000_000
        yaml_ok = yaml_path.is_file() and yaml_path.stat().st_size > 100
        models_detail[key] = {
            "label": spec.label,
            "model_file": spec.model_file,
            "config_file": spec.config_file,
            "ckpt_ready": ckpt_ok,
            "yaml_ready": yaml_ok,
            "ready": ckpt_ok and yaml_ok,
            "size_bytes": ckpt_path.stat().st_size if ckpt_path.is_file() else 0,
        }
        if key in required_keys:
            if not ckpt_ok:
                missing_required.append(f"assets/pymss_weights/{spec.model_file}")
            if not yaml_ok:
                missing_required.append(f"assets/pymss_weights/{spec.config_file}")

    auto_dl = os.environ.get("VG_AGENT_AUTO_DOWNLOAD_SEP_MODELS", "0").strip() == "1"
    return {
        "ready": len(missing_required) == 0 or auto_dl,
        "files_ready": len(missing_required) == 0,
        "required_keys": required_keys,
        "missing": missing_required,
        "weights_dir": str(weights_dir),
        "models": models_detail,
    }


def download_roformer_model(
    repo_root: Path,
    spec_key: str,
    source: str = "modelscope",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """从 ModelScope / hf-mirror / HuggingFace 下载单个 RoFormer 权重到 assets/pymss_weights/。"""
    if spec_key not in ROFORMER_MODEL_SPECS:
        raise ValueError(f"未知 RoFormer 模型 key: {spec_key}")
    spec = ROFORMER_MODEL_SPECS[spec_key]
    weights_dir = _resolve_weights_dir(repo_root)
    weights_dir.mkdir(parents=True, exist_ok=True)
    dest = weights_dir / spec.model_file

    cat = _load_catalog_relpaths(repo_root)
    relpath, cat_size = cat.get(spec.model_file, (spec.catalog_relpath, spec.expected_size_bytes))
    expected_size = cat_size or spec.expected_size_bytes

    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        if progress_cb:
            progress_cb(f"[已就绪] {spec.model_file} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
        return dest

    quoted = urllib.parse.quote(relpath, safe="/")
    source_order = {
        "modelscope": [
            ("modelscope", f"{_MS_BASE_URL}/{quoted}"),
            ("hf-mirror", f"{_HF_MIRROR_BASE_URL}/{quoted}"),
            ("huggingface", f"{_HF_BASE_URL}/{quoted}"),
        ],
        "hf-mirror": [
            ("hf-mirror", f"{_HF_MIRROR_BASE_URL}/{quoted}"),
            ("modelscope", f"{_MS_BASE_URL}/{quoted}"),
            ("huggingface", f"{_HF_BASE_URL}/{quoted}"),
        ],
        "huggingface": [
            ("huggingface", f"{_HF_BASE_URL}/{quoted}"),
            ("hf-mirror", f"{_HF_MIRROR_BASE_URL}/{quoted}"),
            ("modelscope", f"{_MS_BASE_URL}/{quoted}"),
        ],
    }.get(source.strip().lower(), [("modelscope", f"{_MS_BASE_URL}/{quoted}")])

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for src_name, url in source_order:
        try:
            if progress_cb:
                progress_cb(f"[下载] {spec.model_file} <- {src_name} ...")
            existing = tmp.stat().st_size if tmp.is_file() else 0
            headers = {"User-Agent": "VocalGenie-RoFormerDownloader/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing > 0:
                    mode = "ab"
                    downloaded = existing
                else:
                    mode = "wb"
                    downloaded = 0
                cl = resp.headers.get("Content-Length")
                total_size = (downloaded + int(cl)) if (cl and cl.isdigit()) else expected_size
                t_log = time.monotonic()
                with tmp.open(mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if progress_cb and (now - t_log) >= 5.0:
                            pct = (100.0 * downloaded / total_size) if total_size else 0.0
                            progress_cb(
                                f"  -> {spec.model_file}: {downloaded / 1024 / 1024:.1f} / "
                                f"{total_size / 1024 / 1024:.1f} MB ({pct:.1f}%)"
                            )
                            t_log = now
            actual_size = tmp.stat().st_size
            if expected_size > 0 and abs(actual_size - expected_size) > 4096:
                raise RuntimeError(
                    f"下载文件大小不匹配: got {actual_size} bytes, expected {expected_size} bytes"
                )
            tmp.replace(dest)
            if progress_cb:
                progress_cb(f"[完成] {spec.model_file} ({actual_size / 1024 / 1024:.1f} MB)")
            return dest
        except Exception as exc:
            last_err = exc
            if progress_cb:
                progress_cb(f"[警告] {src_name} 下载失败: {exc}，尝试下一个镜像源...")
            continue

    raise RuntimeError(f"下载 RoFormer 模型 {spec.model_file} 失败: {last_err}") from last_err


class RoformerVocalSeparator:
    """基于 myrvc 内置 PyMSS (BS-RoFormer + Mel-Band-RoFormer) 的多阶段人声/伴奏分离器。"""

    def __init__(
        self,
        repo_root: str | Path,
        device: str = "auto",
        gpu_id: int = 0,
        auto_download: bool = False,
        download_source: str = "modelscope",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.weights_dir = _resolve_weights_dir(self.repo_root)
        self.gpu_id = int(gpu_id)
        self.auto_download = bool(auto_download)
        self.download_source = download_source
        self.device = self._resolve_device(device)
        _ensure_pymss_on_path(self.repo_root)

    def _resolve_device(self, device: str) -> str:
        req = str(device or "auto").strip().lower()
        if req == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if req == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _run_single_stage(
        self,
        spec_key: str,
        stereo_44k: np.ndarray,
        use_amp: bool,
        overlap_override: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """运行单个 RoFormer 模型并返回 (desired_44k [N,2], secondary_44k [N,2], provider_label)。"""
        from pymss import MSSeparator

        spec = ROFORMER_MODEL_SPECS[spec_key]
        model_path = self.weights_dir / spec.model_file
        config_path = self.weights_dir / spec.config_file
        if not config_path.is_file():
            raise FileNotFoundError(f"缺少 RoFormer 配置文件: {config_path}")
        if not model_path.is_file():
            if self.auto_download:
                download_roformer_model(
                    self.repo_root,
                    spec_key,
                    source=self.download_source,
                    progress_cb=progress_cb,
                )
            else:
                raise FileNotFoundError(
                    f"算力机缺少 RoFormer 权重文件: {model_path}。"
                    f"请先在 myrvc 根目录执行: python compute_agent/roformer_separator.py --download"
                )

        use_cuda = self.device == "cuda"
        amp_enabled = bool(use_amp and use_cuda)
        overlap_size = int(overlap_override) if overlap_override is not None else spec.overlap_size
        overlap_size = max(0, min(DEFAULT_CHUNK_SIZE - 44100, overlap_size))

        pymss_logger = logging.getLogger(f"vocalgenie.roformer.{spec_key}")
        pymss_logger.setLevel(logging.WARNING)

        sep = None
        try:
            sep = MSSeparator(
                model_type=spec.model_type,
                model_path=str(model_path),
                config_path=str(config_path),
                device="auto" if use_cuda else "cpu",
                device_ids=[self.gpu_id],
                output_format="wav",
                use_tta=False,
                store_dirs={},
                logger=pymss_logger,
                debug=False,
                inference_params={
                    "batch_size": spec.batch_size if use_cuda else 1,
                    "chunk_size": DEFAULT_CHUNK_SIZE,
                    "overlap_size": overlap_size,
                    "standardize": False,
                    "normalize": False,
                    "use_amp": amp_enabled,
                    "cuda_attention_backend": "default",
                },
            )
            if hasattr(sep, "config") and hasattr(sep.config, "training"):
                sep.config.training.use_amp = amp_enabled

            # MSSeparator.separate 接收 channel-first [2, N]，返回 sample-first [N, 2]
            mix_cf = np.ascontiguousarray(stereo_44k.T, dtype=np.float32)
            results = sep.separate(mix_cf, pbar=False)

            desired = results.get(spec.desired_stem)
            secondary = results.get(spec.secondary_stem)
            if desired is None:
                # 兜底大小写匹配
                lower_map = {k.lower(): v for k, v in results.items()}
                desired = lower_map.get(spec.desired_stem.lower())
                secondary = lower_map.get(spec.secondary_stem.lower())
            if desired is None:
                raise RuntimeError(
                    f"RoFormer 模型 {spec.model_file} 缺少预期 stem={spec.desired_stem!r}，实际返回: {list(results.keys())}"
                )
            desired_arr = self._ensure_stereo_sf(desired, stereo_44k.shape[0])
            if secondary is None:
                secondary_arr = np.ascontiguousarray(stereo_44k - desired_arr, dtype=np.float32)
            else:
                secondary_arr = self._ensure_stereo_sf(secondary, stereo_44k.shape[0])

            if not np.isfinite(desired_arr).all() or not np.isfinite(secondary_arr).all():
                raise FloatingPointError(f"RoFormer 模型 {spec.model_file} 输出包含 NaN/Inf")

            provider_tag = f"PyTorch-CUDA({self.gpu_id},amp={int(amp_enabled)})" if use_cuda else "PyTorch-CPU"
            return desired_arr, secondary_arr, provider_tag
        finally:
            if sep is not None:
                try:
                    sep.close()
                except Exception:
                    pass
            del sep
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _ensure_stereo_sf(arr: np.ndarray, expected_frames: int) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.stack([a, a], axis=-1)
        elif a.ndim == 2 and a.shape[0] == 2 and a.shape[1] != 2:
            a = a.T
        a = align_frames(np.ascontiguousarray(a, dtype=np.float32), expected_frames)
        return a

    def separate_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        config: Optional[RoformerSeparationConfig] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> SeparationResult:
        cfg = config or RoformerSeparationConfig()
        t_total = time.perf_counter()
        timings: Dict[str, float] = {}
        providers: Dict[str, List[str]] = {}

        # 统一规范为 [N, 2] float32
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=-1)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        in_frames = arr.shape[0]

        # 仅在入口做 1 次重采样 -> 44.1kHz（RoFormer 原生采样率）
        if int(sample_rate) != ROFORMER_SAMPLE_RATE:
            stereo_44k = resample_audio(arr, int(sample_rate), ROFORMER_SAMPLE_RATE)
        else:
            stereo_44k = np.ascontiguousarray(arr, dtype=np.float32)
        frames_44k = stereo_44k.shape[0]

        # Stage 1: BS-RoFormer 人声与伴奏分离
        v_key = "vocals_ep317" if cfg.vocal_model == "ep_317" else "vocals_ep368"
        if progress_cb:
            progress_cb(f"[Stage 1/4] RoFormer 提取初始人声与纯净伴奏 ({ROFORMER_MODEL_SPECS[v_key].label})...")
        t0 = time.perf_counter()
        raw_vocals_44k, accomp_44k, prov1 = self._run_single_stage(
            v_key,
            stereo_44k,
            use_amp=cfg.use_amp,
            overlap_override=cfg.overlap_override,
            progress_cb=progress_cb,
        )
        providers[v_key] = [prov1]
        timings["stage1_vocals_accomp"] = time.perf_counter() - t0
        del stereo_44k
        gc.collect()

        # Stage 2: Mel-Band-RoFormer Karaoke 剥离和声（可选）
        lead_vocals_44k = raw_vocals_44k
        backing_44k: Optional[np.ndarray] = None
        if cfg.use_karaoke:
            if progress_cb:
                progress_cb("[Stage 2/4] Mel-Band-RoFormer 剥离和声/合唱，提取纯净主唱...")
            t0 = time.perf_counter()
            lead_vocals_44k, backing_44k, prov2 = self._run_single_stage(
                "karaoke",
                raw_vocals_44k,
                use_amp=cfg.use_amp,
                overlap_override=cfg.overlap_override,
                progress_cb=progress_cb,
            )
            providers["karaoke"] = [prov2]
            timings["stage2_karaoke"] = time.perf_counter() - t0

        # Stage 3: Mel-Band-RoFormer Dereverb 去混响（可选）
        dry_vocals_44k = lead_vocals_44k
        reverb_44k: Optional[np.ndarray] = None
        if cfg.use_dereverb:
            d_key = "dereverb_aggr" if cfg.dereverb_mode == "aggressive" else "dereverb_less"
            if progress_cb:
                progress_cb(f"[Stage 3/4] Mel-Band-RoFormer 去除大厅/KTV 混响 ({ROFORMER_MODEL_SPECS[d_key].label})...")
            t0 = time.perf_counter()
            noreverb_44k, reverb_44k, prov3 = self._run_single_stage(
                d_key,
                lead_vocals_44k,
                use_amp=cfg.use_amp,
                overlap_override=cfg.overlap_override,
                progress_cb=progress_cb,
            )
            providers[d_key] = [prov3]
            s = float(max(0.0, min(1.0, cfg.dereverb_strength)))
            if s >= 0.999:
                dry_vocals_44k = noreverb_44k
            elif s <= 0.001:
                dry_vocals_44k = lead_vocals_44k
            else:
                dry_vocals_44k = np.ascontiguousarray(
                    lead_vocals_44k * (1.0 - s) + noreverb_44k * s,
                    dtype=np.float32,
                )
            timings["stage3_dereverb"] = time.perf_counter() - t0

        # 仅在出口做 1 次重采样 -> 48kHz（精准对齐原曲帧数）
        target_sr = int(cfg.output_sample_rate)
        expected_out_frames = (
            in_frames
            if int(sample_rate) == target_sr
            else int(round(frames_44k * float(target_sr) / float(ROFORMER_SAMPLE_RATE)))
        )

        def _to_out_sr(arr44: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if arr44 is None:
                return None
            out = resample_audio(arr44, ROFORMER_SAMPLE_RATE, target_sr) if target_sr != ROFORMER_SAMPLE_RATE else arr44
            return align_frames(out, expected_out_frames)

        accomp_out = _to_out_sr(accomp_44k)
        raw_vocals_out = _to_out_sr(raw_vocals_44k)
        lead_vocals_out = _to_out_sr(lead_vocals_44k)
        dry_vocals_out = _to_out_sr(dry_vocals_44k)
        backing_out = _to_out_sr(backing_44k)
        reverb_out = _to_out_sr(reverb_44k)

        # Stage 4: 轻量 DSP 调理（高通 65Hz + 温和尾音居中 + Lookahead 软门控）
        clean_vocals_out = dry_vocals_out
        if cfg.use_dsp_cleanup and dry_vocals_out is not None:
            if progress_cb:
                progress_cb("[Stage 4/4] 执行高通 65Hz / Lookahead 静音门控轻量清洗...")
            t0 = time.perf_counter()
            clean_vocals_out = condition_clean_vocals(
                dry_vocals_out,
                sr=target_sr,
                highpass_hz=cfg.highpass_hz,
                center_focus_strength=cfg.center_focus_strength,
                gate_threshold_db=cfg.gate_threshold_db,
                gate_floor_db=cfg.gate_floor_db,
                lookahead_ms=cfg.gate_lookahead_ms,
                hold_ms=cfg.gate_hold_ms,
                release_ms=cfg.gate_release_ms,
            )
            timings["stage4_dsp"] = time.perf_counter() - t0

        if cfg.output_mono and clean_vocals_out is not None:
            clean_vocals_out = np.ascontiguousarray(
                0.5 * (clean_vocals_out[:, 0] + clean_vocals_out[:, 1]),
                dtype=np.float32,
            )

        timings["total"] = time.perf_counter() - t_total
        return SeparationResult(
            clean_vocals=clean_vocals_out,  # type: ignore[arg-type]
            accompaniment=accomp_out,
            raw_vocals=raw_vocals_out,      # type: ignore[arg-type]
            lead_vocals=lead_vocals_out,    # type: ignore[arg-type]
            dry_vocals=dry_vocals_out,      # type: ignore[arg-type]
            backing_vocals=backing_out,
            reverb_stem=reverb_out,
            sample_rate=target_sr,
            providers=providers,
            timings_sec=timings,
        )

    def release_all(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_single_roformer_dereverb(
    mono_audio: np.ndarray,
    sr: int,
    repo_root: Path,
    mode: str = "less_aggressive",
    device: str = "auto",
) -> np.ndarray:
    """对单声道用户参考干声执行一次 Mel-Band-RoFormer 去混响，消除手机室内录音房间味。"""
    arr = np.asarray(mono_audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    in_len = len(arr)
    stereo = np.stack([arr, arr], axis=-1).astype(np.float32)
    if int(sr) != ROFORMER_SAMPLE_RATE:
        stereo_44k = resample_audio(stereo, int(sr), ROFORMER_SAMPLE_RATE)
    else:
        stereo_44k = np.ascontiguousarray(stereo, dtype=np.float32)

    sep = RoformerVocalSeparator(repo_root=repo_root, device=device, auto_download=False)
    try:
        d_key = "dereverb_aggr" if mode == "aggressive" else "dereverb_less"
        noreverb_44k, _, _ = sep._run_single_stage(d_key, stereo_44k, use_amp=True)
    finally:
        sep.release_all()

    out_mono = 0.5 * (noreverb_44k[:, 0] + noreverb_44k[:, 1])
    if int(sr) != ROFORMER_SAMPLE_RATE:
        out_mono = resample_audio(out_mono[:, None], ROFORMER_SAMPLE_RATE, int(sr))[:, 0]
    if len(out_mono) > in_len:
        out_mono = out_mono[:in_len]
    elif len(out_mono) < in_len:
        out_mono = np.pad(out_mono, (0, in_len - len(out_mono)))
    return np.ascontiguousarray(out_mono, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="VocalGenie RoFormer 分离模块 CLI（支持权重下载与单曲测试）")
    parser.add_argument("--download", action="store_true", help="下载推荐 2 件套 RoFormer 权重 (ep_368 + dereverb_less，约 1.48 GB)")
    parser.add_argument("--download-all", action="store_true", help="下载全部 5 个 RoFormer 权重（含 karaoke / ep_317 / 激进去混响）")
    parser.add_argument("--models", nargs="+", choices=list(ROFORMER_MODEL_SPECS.keys()), default=None, help="指定下载的模型 key 列表")
    parser.add_argument("--source", choices=["modelscope", "hf-mirror", "huggingface"], default="modelscope")
    parser.add_argument("--status", action="store_true", help="检查 RoFormer 权重就绪状态")
    parser.add_argument("--input", "-i", type=Path, help="测试分离单个音频文件")
    parser.add_argument("--output-dir", "-o", type=Path, default=None)
    parser.add_argument("--vocal-model", choices=["ep_368", "ep_317"], default="ep_368")
    parser.add_argument("--dereverb-mode", choices=["less_aggressive", "aggressive"], default="less_aggressive")
    parser.add_argument("--use-karaoke", action="store_true", help="开启 Stage 2 去和声（默认关闭以防副歌吞字）")
    parser.add_argument("--no-karaoke", action="store_true", help="兼容参数：关闭 Stage 2 去和声（当前已是默认行为）")
    parser.add_argument("--no-dereverb", action="store_true")
    parser.add_argument("--save-intermediates", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.status:
        print(json.dumps(check_roformer_models_status(repo_root), indent=2, ensure_ascii=False))
        return 0

    if args.download or args.download_all or args.models:
        if args.models:
            keys = list(args.models)
        elif args.download_all:
            keys = list(ROFORMER_MODEL_SPECS.keys())
        else:
            keys = list(DEFAULT_ROFORMER_KEYS)
        for k in keys:
            download_roformer_model(repo_root, k, source=args.source, progress_cb=lambda m: print(m, flush=True))
        print(json.dumps(check_roformer_models_status(repo_root), indent=2, ensure_ascii=False))
        return 0

    if args.input:
        src = args.input.resolve()
        out_dir = (args.output_dir or src.parent).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        audio_48k = load_audio_48k_stereo(src)
        cfg = RoformerSeparationConfig(
            vocal_model=args.vocal_model,
            use_karaoke=bool(args.use_karaoke and not args.no_karaoke),
            use_dereverb=not args.no_dereverb,
            dereverb_mode=args.dereverb_mode,
        )
        sep = RoformerVocalSeparator(repo_root=repo_root, device=args.device, auto_download=False)
        res = sep.separate_audio(audio_48k, INTERNAL_SAMPLE_RATE, config=cfg, progress_cb=lambda m: print(m, flush=True))
        stem = src.stem
        sf.write(str(out_dir / f"{stem}_roformer_clean_vocals.wav"), res.clean_vocals, res.sample_rate, subtype="FLOAT")
        if res.accompaniment is not None:
            sf.write(str(out_dir / f"{stem}_roformer_accomp.wav"), res.accompaniment, res.sample_rate, subtype="FLOAT")
        if args.save_intermediates:
            sf.write(str(out_dir / f"{stem}_roformer_s1_vocals.wav"), res.raw_vocals, res.sample_rate, subtype="FLOAT")
            sf.write(str(out_dir / f"{stem}_roformer_s2_lead.wav"), res.lead_vocals, res.sample_rate, subtype="FLOAT")
            sf.write(str(out_dir / f"{stem}_roformer_s3_dry.wav"), res.dry_vocals, res.sample_rate, subtype="FLOAT")
            if res.backing_vocals is not None:
                sf.write(str(out_dir / f"{stem}_roformer_s2_backing.wav"), res.backing_vocals, res.sample_rate, subtype="FLOAT")
        print("Timings:", json.dumps({k: round(v, 2) for k, v in res.timings_sec.items()}, ensure_ascii=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
