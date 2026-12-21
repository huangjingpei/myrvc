# -*- coding: utf-8 -*-
"""
VocalGenie 算力机侧 Stage 2.5：基于已分离纯干声 (clean_vocal_48k.wav) 的 AI 歌词识别与标准 LRC 生成器。

核心设计要点（针对“唱歌干声”专项调优）：
1. 输入源为 Stage 1 MDX 分离后的无伴奏、无混响纯人声，避免伴奏鼓点对 ASR 的严重干扰；
2. 结合 Stage 2 产出的精确人声区间 intervals.json + Silero VAD + 常见幻觉词过滤，彻底杜绝前奏/间奏瞎编字幕；
3. 注入歌名与歌手作为 initial_prompt，提升副歌关键词与专有名词识别率；
4. 利用词级时间戳按唱段停顿（>=0.55s）与行长自动断句，输出标准 UTF-8 [mm:ss.xx] KTV 滚动歌词；
5. 严格隔离显存并非阻断降级：未安装 faster-whisper 或模型缺失时优雅跳过，绝不影响伴奏与 .vgfeat 交付；
6. 国内部署友好：优先读取本地离线目录 assets/asr/<model_name>，也支持 HF_ENDPOINT 镜像（默认 hf-mirror.com）。
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union


DEFAULT_ASR_MODEL = "large-v3-turbo"
SUPPORTED_ASR_MODELS = ("large-v3-turbo", "medium", "small", "base", "tiny", "large-v3")
DEFAULT_PYPI_MIRRORS = (
    "https://mirrors.aliyun.com/pypi/simple",
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://pypi.org/simple",
)
# 兼容 faster-whisper 1.0.x（未内置 large-v3-turbo 短名映射）时的 HuggingFace 仓库回退
_MODEL_HF_REPO_FALLBACK = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

# 国内直连魔搭 ModelScope（走阿里云国内 CDN cdn-lfs-cn-1.modelscope.cn，绝不跳转被墙的 huggingface.co / aws.cdn.hf.co）
_MODELSCOPE_REPOS: Dict[str, Tuple[str, ...]] = {
    "large-v3-turbo": (
        "pengzhendong/faster-whisper-large-v3-turbo",
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    ),
    "turbo": (
        "pengzhendong/faster-whisper-large-v3-turbo",
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    ),
    "large-v3": ("Systran/faster-whisper-large-v3",),
    "medium": ("Systran/faster-whisper-medium",),
    "small": ("Systran/faster-whisper-small",),
    "base": ("Systran/faster-whisper-base",),
    "tiny": ("Systran/faster-whisper-tiny",),
}
_ASR_REQUIRED_FILES = {
    "config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.json",
    "vocabulary.txt",
    "preprocessor_config.json",
}

_CUDA_DLL_HANDLES: List[Any] = []
_CUDA_DLLS_REGISTERED = False


def ensure_windows_cuda_dll_dirs() -> List[str]:
    """
    Windows 关键修复：ctranslate2 4.x 依赖 CUDA 12（cublas64_12.dll / cudnn*.dll），
    而 PyTorch / nvidia-cublas-cu12 / nvidia-cudnn-cu12 的 DLL 位于 site-packages 子目录而不在系统 PATH 中。
    必须在 import ctranslate2 之前注册 DLL 搜索路径并优先导入 torch，否则 ctranslate2.get_cuda_device_count() 会返回 0！
    """
    global _CUDA_DLLS_REGISTERED
    if os.name != "nt" or _CUDA_DLLS_REGISTERED:
        return []
    _CUDA_DLLS_REGISTERED = True

    added: List[str] = []
    seen: set = set()
    candidates: List[Path] = []

    # 1) 优先导入 torch（自动初始化并加载 torch\lib 里的 cuBLAS / cuDNN）
    try:
        import torch  # type: ignore[import-not-found]
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            candidates.append(torch_lib)
    except Exception:
        pass

    # 2) 扫描 site-packages 下 nvidia/*/bin 与 onnxruntime/capi
    import sys as _sys
    for sp_str in list(_sys.path):
        if not sp_str:
            continue
        sp = Path(sp_str)
        nv_root = sp / "nvidia"
        if nv_root.is_dir():
            try:
                for child in nv_root.iterdir():
                    bdir = child / "bin"
                    if bdir.is_dir():
                        candidates.append(bdir)
            except OSError:
                pass
        ort_capi = sp / "onnxruntime" / "capi"
        if ort_capi.is_dir():
            candidates.append(ort_capi)

    cuda_path = (os.environ.get("CUDA_PATH") or "").strip()
    if cuda_path:
        cbin = Path(cuda_path) / "bin"
        if cbin.is_dir():
            candidates.append(cbin)

    cur_path = os.environ.get("PATH", "")
    prepend_entries: List[str] = []
    for d in candidates:
        key = str(d.resolve()).lower()
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        ds = str(d.resolve())
        try:
            if hasattr(os, "add_dll_directory"):
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(ds))
        except Exception:
            pass
        if ds.lower() not in cur_path.lower():
            prepend_entries.append(ds)
        added.append(ds)

    if prepend_entries:
        os.environ["PATH"] = os.pathsep.join(prepend_entries) + os.pathsep + cur_path
    return added


def select_working_pypi_mirror(package: str = "ctranslate2", timeout_sec: int = 8) -> str:
    """
    依次探测国内外 PyPI 镜像源对目标包的实际 HTTP 200 可达性（规避部分镜像对云主机 IDC IP 返回 HTTP 403
    导致 pip 静默报 'from versions: none' 的坑）。诊断日志输出到 stderr，最终 URL 输出给调用方。
    """
    import sys
    import urllib.request

    for mirror in DEFAULT_PYPI_MIRRORS:
        url = f"{mirror.rstrip('/')}/{package}/"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pip/24.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read(65536)
                if status == 200 and package.encode("ascii") in body:
                    return mirror
                print(f"[镜像跳过] {mirror} -> HTTP {status}", file=sys.stderr)
        except Exception as exc:
            print(f"[镜像跳过] {mirror} -> {exc}", file=sys.stderr)
    return DEFAULT_PYPI_MIRRORS[0]


def _download_file_resumable(url: str, dest: Path, expected_size: Optional[int] = None, timeout_sec: int = 60) -> None:
    """纯标准库流式断点续传下载（不依赖 huggingface_hub，支持 HTTP 206 续传与实时进度打印）。"""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_size and dest.stat().st_size == expected_size:
        print(f"  [跳过] {dest.name} 已完整存在 ({expected_size / (1024 * 1024):.1f} MB)", flush=True)
        return

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size and existing > expected_size:
        part.unlink(missing_ok=True)
        existing = 0

    headers = {"User-Agent": "VocalGenie-ComputeAgent/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = getattr(resp, "status", 200)
        if status == 206 and existing > 0:
            mode = "ab"
            written = existing
            cr = resp.headers.get("Content-Range") or ""
            total = expected_size
            if "/" in cr:
                tail = cr.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total = int(tail)
        else:
            mode = "wb"
            written = 0
            cl = resp.headers.get("Content-Length")
            total = int(cl) if (cl and cl.isdigit()) else expected_size

        t_start = time.monotonic()
        last_print = t_start
        start_written = written
        with part.open(mode) as fh:
            while True:
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if total and total >= 5 * 1024 * 1024 and (now - last_print) >= 2.0:
                    pct = min(100.0, written * 100.0 / total)
                    speed = (written - start_written) / max(0.1, now - t_start) / (1024 * 1024)
                    print(
                        f"  [下载] {dest.name}: {written / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%, {speed:.1f} MB/s)",
                        flush=True,
                    )
                    last_print = now

    if expected_size and written != expected_size:
        raise IOError(f"{dest.name} 大小校验不一致: expected={expected_size} actual={written}")
    if written <= 0:
        raise IOError(f"{dest.name} 下载结果为空")
    part.replace(dest)
    print(f"  [完成] {dest.name} ({written / (1024 * 1024):.2f} MB)", flush=True)


def _download_from_modelscope(model_name: str, output_dir: Path) -> Optional[str]:
    """优先从魔搭 ModelScope 国内 CDN 下载 CTranslate2 模型文件（支持断点续传）。"""
    import urllib.request

    repos = _MODELSCOPE_REPOS.get(model_name.lower())
    if not repos:
        return None

    last_err: Optional[Exception] = None
    for repo in repos:
        try:
            api_url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master"
            req = urllib.request.Request(api_url, headers={"User-Agent": "VocalGenie-ComputeAgent/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                payload = json.loads(r.read().decode("utf-8"))
            files = [
                f for f in (payload.get("Data") or {}).get("Files", [])
                if f.get("Type") == "blob" and f.get("Path") in _ASR_REQUIRED_FILES
            ]
            names = {f["Path"] for f in files}
            if "model.bin" not in names or "config.json" not in names:
                continue
            print(f"[ModelScope 国内高速源] 命中仓库 {repo}，共 {len(files)} 个模型文件...", flush=True)
            # 先下小配置再下大权重 model.bin
            files.sort(key=lambda item: int(item.get("Size") or 0))
            for item in files:
                fname = str(item["Path"])
                fsize = int(item.get("Size") or 0) or None
                dl_url = f"https://modelscope.cn/models/{repo}/resolve/master/{fname}"
                _download_file_resumable(dl_url, output_dir / fname, expected_size=fsize)
            if (output_dir / "model.bin").is_file() and (output_dir / "config.json").is_file():
                return str(output_dir.resolve())
        except Exception as exc:
            last_err = exc
            print(f"[ModelScope 源重试] {repo} 下载异常: {exc}", flush=True)
    if last_err is not None:
        print(f"[提示] ModelScope 均失败（{last_err}），自动尝试 HuggingFace 源...", flush=True)
    return None


# OpenAI Whisper (PyTorch .pt) 国内直连魔搭 ModelScope + 官方 Azure CDN 备份
# 适用于 cu118 环境直接复用现有 torch==2.7.1+cu118 GPU（零 CUDA 12 依赖，绝不污染 cu118 / onnxruntime-gpu 1.18）
_OPENAI_WHISPER_PT_SPECS: Dict[str, Dict[str, Any]] = {
    "large-v3-turbo": {
        "filename": "large-v3-turbo.pt",
        "whisper_alias": "turbo",
        "size": 1617941637,
        "urls": (
            "https://modelscope.cn/models/iic/Whisper-large-v3-turbo/resolve/master/large-v3-turbo.pt",
            "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
        ),
    },
    "turbo": {
        "filename": "large-v3-turbo.pt",
        "whisper_alias": "turbo",
        "size": 1617941637,
        "urls": (
            "https://modelscope.cn/models/iic/Whisper-large-v3-turbo/resolve/master/large-v3-turbo.pt",
            "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
        ),
    },
    "large-v3": {
        "filename": "large-v3.pt",
        "whisper_alias": "large-v3",
        "size": 3087371615,
        "urls": (
            "https://modelscope.cn/models/iic/Whisper-large-v3/resolve/master/large-v3.pt",
            "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
        ),
    },
    "medium": {
        "filename": "medium.pt",
        "whisper_alias": "medium",
        "size": None,
        "urls": (
            "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt",
        ),
    },
    "small": {
        "filename": "small.pt",
        "whisper_alias": "small",
        "size": None,
        "urls": (
            "https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt",
        ),
    },
    "base": {
        "filename": "base.pt",
        "whisper_alias": "base",
        "size": None,
        "urls": (
            "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt",
        ),
    },
    "tiny": {
        "filename": "tiny.pt",
        "whisper_alias": "tiny",
        "size": None,
        "urls": (
            "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt",
        ),
    },
}


def download_pytorch_whisper_pt(model_name: str, asr_root: Path) -> str:
    """下载 OpenAI Whisper PyTorch (.pt) 权重至 assets/asr/<model>.pt（优先 ModelScope 国内 CDN，支持断点续传）。"""
    clean_name = (model_name or DEFAULT_ASR_MODEL).strip().lower() or DEFAULT_ASR_MODEL
    spec = _OPENAI_WHISPER_PT_SPECS.get(clean_name)
    if not spec:
        raise ValueError(f"不支持的 PyTorch Whisper 模型名: {model_name}")
    asr_root.mkdir(parents=True, exist_ok=True)
    dest = asr_root / str(spec["filename"])
    expected_size = spec.get("size")
    last_err: Optional[Exception] = None
    for url in spec["urls"]:
        try:
            src_label = "ModelScope 国内高速源" if "modelscope.cn" in url else "OpenAI Azure CDN"
            print(f"[{src_label}] 下载 {dest.name} -> {dest}", flush=True)
            _download_file_resumable(url, dest, expected_size=expected_size)
            if dest.is_file() and dest.stat().st_size > 1024 * 1024:
                return str(dest.resolve())
        except Exception as exc:
            last_err = exc
            print(f"[下载源重试] {url} 失败: {exc}", flush=True)
    raise RuntimeError(f"所有 PyTorch Whisper 模型源均下载失败: {last_err}")


def resolve_pytorch_whisper_pt(repo_root: Path, model_name: str) -> Tuple[str, bool]:
    """解析本地 PyTorch Whisper .pt 权重路径，返回 (pt_path_or_alias, is_local_file)。"""
    clean_name = (model_name or DEFAULT_ASR_MODEL).strip() or DEFAULT_ASR_MODEL
    direct = Path(clean_name)
    if direct.is_file() and direct.suffix.lower() == ".pt":
        return str(direct.resolve()), True

    low = clean_name.lower()
    spec = _OPENAI_WHISPER_PT_SPECS.get(low)
    cand_names: List[str] = []
    if spec:
        cand_names.append(str(spec["filename"]))
        alias = str(spec["whisper_alias"])
        if f"{alias}.pt" not in cand_names:
            cand_names.append(f"{alias}.pt")
    if f"{clean_name}.pt" not in cand_names:
        cand_names.append(f"{clean_name}.pt")

    search_dirs: List[Path] = []
    env_dir = (os.environ.get("VG_AGENT_WHISPER_MODEL_DIR") or "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(Path(repo_root) / "assets" / "asr")

    for d in search_dirs:
        if not d.is_dir():
            continue
        for fn in cand_names:
            p = d / fn
            if p.is_file() and p.stat().st_size > 1024 * 1024:
                return str(p.resolve()), True

    alias_fallback = str(spec["whisper_alias"]) if spec else clean_name
    return alias_fallback, False


def _load_audio_16k_mono_float32(
    dry_vocal_path: Path,
    vocal_spans: Sequence[Tuple[float, float]] = (),
) -> Any:
    """
    直接用 soundfile + scipy 将已分离的 48kHz 纯干声重采样为 16kHz 单声道 float32 numpy 数组，
    免除外部 ffmpeg 子进程依赖；同时结合 Stage 2 的 intervals.json 将纯前奏/间奏静音置零，
    防止 PyTorch Whisper 在长前奏中产生幻觉字幕。
    """
    import math
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(dry_vocal_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    else:
        audio = np.asarray(audio, dtype=np.float32)

    target_sr = 16000
    sr_int = int(sr)
    if sr_int != target_sr and audio.size > 0:
        try:
            from scipy.signal import resample_poly
            g = math.gcd(sr_int, target_sr)
            audio = resample_poly(audio, target_sr // g, sr_int // g).astype(np.float32, copy=False)
        except Exception:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr_int, target_sr=target_sr).astype(np.float32, copy=False)

    # 利用 Stage 2 精确人声发声区间（外扩 ±0.8s 留出字头字尾余量）屏蔽纯前奏/间奏残余噪声
    if vocal_spans and audio.size > 0:
        mask = np.zeros(audio.size, dtype=bool)
        pad_sec = 0.8
        for b, e in vocal_spans:
            i0 = max(0, int((float(b) - pad_sec) * target_sr))
            i1 = min(audio.size, int((float(e) + pad_sec) * target_sr))
            if i1 > i0:
                mask[i0:i1] = True
        if mask.any():
            audio = np.where(mask, audio, np.float32(0.0))

    return np.ascontiguousarray(audio, dtype=np.float32)


def download_asr_model_to_dir(model_name: str, output_dir: Path) -> str:
    """下载 CTranslate2 ASR 模型至离线目录：国内优先走 ModelScope 阿里云 CDN（支持断点续传），失败再回退 HF。"""
    clean_name = (model_name or DEFAULT_ASR_MODEL).strip() or DEFAULT_ASR_MODEL
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 优先走 ModelScope 国内直连 CDN（规避 hf-mirror 重定向至被墙的 huggingface.co / aws.cdn.hf.co）
    if os.environ.get("VG_AGENT_USE_MODELSCOPE", "1").strip() != "0":
        ms_dir = _download_from_modelscope(clean_name, output_dir)
        if ms_dir:
            return ms_dir

    # 2. 回退 huggingface_hub / HF_ENDPOINT
    from faster_whisper.utils import download_model  # type: ignore[import-not-found]
    try:
        return str(download_model(clean_name, output_dir=str(output_dir)))
    except ValueError:
        repo_id = _MODEL_HF_REPO_FALLBACK.get(clean_name.lower())
        if not repo_id:
            raise
        return str(download_model(repo_id, output_dir=str(output_dir)))

# Whisper 在静音/纯音乐段最常见的幻觉短语黑名单（全部小写匹配）
HALLUCINATION_SUBSTRINGS = (
    "请不吝点赞",
    "点赞订阅",
    "订阅转发",
    "打赏支持",
    "明镜与点点",
    "优优独播剧场",
    "字幕由",
    "字幕提供",
    "字幕制作",
    "感谢观看",
    "谢谢观看",
    "谢谢大家观看",
    "感谢收看",
    "请订阅",
    "欢迎订阅",
    "amara.org",
    "subtitles by",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "mbc 뉴스",
    "시청해주셔서 감사합니다",
)

# 句末多余标点清洗（KTV 歌词通常不保留句尾逗号/句号/顿号）
_TRAILING_PUNCT_RE = re.compile(r"[，。、；：,;:\.\s]+$")
_LEADING_PUNCT_RE = re.compile(r"^[，。、；：,;:\.\s]+")
_BREAK_PUNCT_RE = re.compile(r"[，。！？；、,.!?;]$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{7,}")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
# 逐字/逐词切分：单个中日韩字符/全角字符，或连续英文/数字/撇号/连字符词，或标点符号
_UNIT_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|"
    r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*|"
    r"[^\s]"
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ALNUM_OR_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")


@dataclass
class WordTiming:
    start: float
    end: float
    text: str


@dataclass
class KtvLyricLine:
    start: float
    end: float
    text: str
    words: List[WordTiming] = field(default_factory=list)


def _format_mm_ss_cs(sec: float) -> str:
    ms = max(0, int(round(float(sec) * 1000.0)))
    total_cs = (ms + 5) // 10
    minutes = total_cs // 6000
    seconds = (total_cs % 6000) // 100
    centis = total_cs % 100
    return f"{minutes:02d}:{seconds:02d}.{centis:02d}"


def format_lrc_timestamp(sec: float) -> str:
    return f"[{_format_mm_ss_cs(sec)}]"


def format_enhanced_timestamp(sec: float) -> str:
    return f"<{_format_mm_ss_cs(sec)}>"


def _effective_char_units(text: str) -> float:
    """估算屏幕显示宽度单位（1 个汉字 = 1.0，1 个 ASCII 字符 = 0.55），用于舒适 KTV 断行。"""
    units = 0.0
    for ch in text:
        if ord(ch) > 127:
            units += 1.0
        else:
            units += 0.55
    return units


def clean_lyric_line(raw: str) -> str:
    if not raw:
        return ""
    s = raw.replace("\r", " ").replace("\n", " ").strip()
    s = _MULTI_SPACE_RE.sub(" ", s)
    # 去掉中文汉字之间 Whisper 偶尔插入的多余空格，保留英文单词空格
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    s = _LEADING_PUNCT_RE.sub("", s)
    s = _TRAILING_PUNCT_RE.sub("", s)
    return s.strip()


def is_hallucination_line(text: str) -> bool:
    if not text:
        return True
    cleaned = clean_lyric_line(text)
    if not cleaned:
        return True
    # 过滤纯符号/纯数字杂音
    alnum = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", cleaned)
    if len(alnum) == 0:
        return True
    low = cleaned.lower()
    for bad in HALLUCINATION_SUBSTRINGS:
        if bad in low:
            return True
    if "http://" in low or "https://" in low or "www." in low:
        return True
    if _REPEAT_CHAR_RE.search(cleaned):
        return True
    return False


def parse_vocal_interval_spans(
    intervals_obj: Optional[Dict[str, Any]],
    sample_rate: int = 48000,
) -> List[Tuple[float, float]]:
    if not intervals_obj or not isinstance(intervals_obj, dict):
        return []
    raw = intervals_obj.get("vocal_intervals")
    if not isinstance(raw, list):
        return []
    sr = float(sample_rate if sample_rate > 0 else 48000)
    spans: List[Tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        bf = item.get("begin_frame")
        ef = item.get("end_frame")
        if isinstance(bf, (int, float)) and isinstance(ef, (int, float)) and ef > bf:
            spans.append((float(bf) / sr, float(ef) / sr))
    return spans


def overlaps_vocal_intervals(
    start_sec: float,
    end_sec: float,
    spans: Sequence[Tuple[float, float]],
    tolerance_sec: float = 0.65,
) -> bool:
    if not spans:
        return True
    s0 = max(0.0, float(start_sec) - tolerance_sec)
    e0 = max(s0, float(end_sec) + tolerance_sec)
    for b, e in spans:
        if e >= s0 and b <= e0:
            return True
    return False


def build_singing_prompt(
    song_title: str = "",
    song_artist: str = "",
    language: str = "auto",
) -> str:
    title = (song_title or "").strip()
    artist = (song_artist or "").strip()
    lang = (language or "auto").strip().lower()
    if lang == "en":
        parts = ["Song lyrics."]
        if title:
            parts.append(f"Title: {title}.")
        if artist:
            parts.append(f"Artist: {artist}.")
        return " ".join(parts)
    if lang == "yue":
        head = "以下是一首粤语歌曲的歌词"
    else:
        head = "以下是一首歌曲的简体中文歌词"
    extras: List[str] = []
    if title:
        extras.append(f"歌名《{title}》")
    if artist:
        extras.append(f"演唱：{artist}")
    if extras:
        return head + "，" + "，".join(extras) + "。"
    return head + "。"


def _is_cjk(ch: str) -> bool:
    return bool(ch and _CJK_CHAR_RE.search(ch))


_ZH_CONVERTER: Any = None
_ZH_CONVERTER_INIT = False


def normalize_chinese_script(text: str, language: str = "auto") -> str:
    """
    若算力机已安装轻量简繁转换库（zhconv 或 opencc），将 Whisper 偶发输出的繁体字
    统一转为简体（保留粤语特有口语字如 嘅/咗/喺/唔/啲/冇，只转通用繁体如 風->风、黃->黄），
    提升屏幕观感一致性并确保简体歌词全文检索稳定命中；未安装时原样无痛返回。
    """
    if not text:
        return text
    lang = (language or "auto").strip().lower()
    if lang == "en":
        return text
    if not _HAN_RE.search(text):
        return text
    global _ZH_CONVERTER, _ZH_CONVERTER_INIT
    if not _ZH_CONVERTER_INIT:
        _ZH_CONVERTER_INIT = True
        try:
            import zhconv  # type: ignore[import-not-found]
            _ZH_CONVERTER = ("zhconv", zhconv)
        except Exception:
            try:
                from opencc import OpenCC  # type: ignore[import-not-found]
                _ZH_CONVERTER = ("opencc", OpenCC("t2s"))
            except Exception:
                _ZH_CONVERTER = None
    if not _ZH_CONVERTER:
        return text
    kind, conv = _ZH_CONVERTER
    try:
        if kind == "zhconv":
            return str(conv.convert(text, "zh-cn"))
        if kind == "opencc":
            return str(conv.convert(text))
    except Exception:
        pass
    return text


def _resolve_compatible_whisper_lang(model_name: str, language: str) -> Optional[str]:
    """
    保护模型与语种兼容性：Whisper 仅 large-v3 / large-v3-turbo / turbo 支持独立 <|yue|> 粤语 Token；
    若管理员选用了 medium / small / base / tiny 同时指定 yue，自动回退为 zh（保留粤语 Prompt），避免抛 ValueError。
    """
    norm_lang = (language or "auto").strip().lower()
    if norm_lang in ("", "auto"):
        return None
    if norm_lang == "yue":
        low_model = (model_name or "").strip().lower()
        if not any(tag in low_model for tag in ("large-v3", "turbo", "v3")):
            return "zh"
    return norm_lang


def _expand_raw_words_to_char_timings(
    raw_words: Sequence[Tuple[float, float, str]],
    duration_sec: Optional[float] = None,
) -> List[WordTiming]:
    """
    将 Whisper 词级时间戳细分为增强型 LRC 的逐字（中文）/逐词（英文）时间跨度：
    - 多字中文词（如 "小黄花"）按字符数均匀插值到单字，确保每个汉字精准高亮；
    - 英文单词保持整词粒度并保留词间空格；
    - 自动平滑 0 时长词（w_start == w_end），避免连续多字挤在同一个时间戳一起亮；
    - 自动剥离行首/行尾多余标点，中间标点归并到前一个有效字/词，不单独占用高亮跳变；
    - 保证时间戳严格单调（相邻字间隔 >= 0.02s）并裁剪在合法曲长范围内。
    """
    units: List[Dict[str, Any]] = []
    raw_len = len(raw_words)
    for raw_idx, (w_start, w_end, w_raw) in enumerate(raw_words):
        if not w_raw:
            continue
        safe_raw = w_raw.replace("\r", " ").replace("\n", " ").replace("<", "").replace(">", "")
        has_leading_space = len(safe_raw) > 0 and safe_raw[0].isspace()
        has_trailing_space = len(safe_raw) > 0 and safe_raw[-1].isspace()
        tokens = _UNIT_TOKEN_RE.findall(safe_raw)
        if not tokens:
            continue

        st = max(0.0, float(w_start))
        en = max(st, float(w_end))
        if duration_sec is not None and duration_sec > 0:
            max_t = max(0.0, float(duration_sec))
            st = min(st, max_t)
            en = min(max(en, st), max_t)

        # 仅对含字/词内容的 token 分配时间权重；纯标点归附前一个 token
        core_indices = [idx for idx, tok in enumerate(tokens) if _ALNUM_OR_CJK_RE.search(tok)]
        if not core_indices:
            # 整块都是标点：若是表达性标点且前面已有 token，直接附加；否则丢弃
            punct_str = "".join(tokens)
            if units and not _TRAILING_PUNCT_RE.fullmatch(punct_str):
                units[-1]["text"] += punct_str
                units[-1]["end"] = max(units[-1]["end"], en)
            continue

        # 把 token 间的附属标点合并到对应核心字/词上
        grouped: List[str] = []
        for idx, tok in enumerate(tokens):
            if idx in core_indices:
                grouped.append(tok)
            else:
                if grouped:
                    grouped[-1] += tok
                elif units:
                    units[-1]["text"] += tok
                # 行首标点直接忽略

        if not grouped:
            continue

        weights = [1.0 if _is_cjk(g) else max(1.0, len(g) * 0.55) for g in grouped]
        total_w = sum(weights) or 1.0
        span = max(0.0, en - st)
        # 修复 Whisper DTW 偶发 0 时长词（start == end）：借用下一词起点或按每字保底 0.08s 展开，杜绝多字挤在同一拍点
        min_needed = 0.04 * len(grouped)
        if span < min_needed:
            next_hint: Optional[float] = None
            if raw_idx + 1 < raw_len:
                nxt_s = max(0.0, float(raw_words[raw_idx + 1][0]))
                if nxt_s > st + 0.01 and (nxt_s - st) <= 1.2:
                    next_hint = nxt_s
            fallback_span = 0.08 * len(grouped)
            if next_hint is not None:
                span = max(span, min(next_hint - st, fallback_span))
            else:
                span = max(span, fallback_span)
            en = st + span
            if duration_sec is not None and duration_sec > 0:
                en = min(en, max(st, float(duration_sec)))
                span = max(0.0, en - st)

        cur = st
        for g_idx, g_text in enumerate(grouped):
            dt = span * (weights[g_idx] / total_w)
            g_start = cur
            g_end = cur + dt if g_idx + 1 < len(grouped) else en
            cur = g_end
            units.append({
                "start": g_start,
                "end": max(g_start, g_end),
                "text": g_text,
                "lead_sp": has_leading_space and g_idx == 0,
                "trail_sp": has_trailing_space and g_idx == len(grouped) - 1,
            })

    if not units:
        return []

    # 清洗行首、行尾标点（保持与 clean_lyric_line 视觉一致）
    while units:
        cleaned_first = _LEADING_PUNCT_RE.sub("", units[0]["text"])
        if cleaned_first:
            units[0]["text"] = cleaned_first
            break
        units.pop(0)
    while units:
        cleaned_last = _TRAILING_PUNCT_RE.sub("", units[-1]["text"])
        if cleaned_last:
            units[-1]["text"] = cleaned_last
            break
        units.pop()

    if not units:
        return []

    # 在需要空格的相邻词之间补回单个空格（纯汉字之间不加空格，英文/中英混排保留空格）
    for i in range(len(units) - 1):
        cur_txt = units[i]["text"]
        nxt_txt = units[i + 1]["text"]
        cur_last = cur_txt[-1] if cur_txt else ""
        nxt_first = nxt_txt[0] if nxt_txt else ""
        both_cjk = _is_cjk(cur_last) and _is_cjk(nxt_first)
        if not both_cjk:
            need_space = (
                units[i]["trail_sp"]
                or units[i + 1]["lead_sp"]
                or (cur_last.isascii() and cur_last.isalnum() and nxt_first.isascii() and nxt_first.isalnum())
            )
            if need_space and not cur_txt.endswith(" "):
                units[i]["text"] = cur_txt + " "

    # 强制严格单调时间戳（相邻字起点至少递增 0.02s，确保百分之一秒四舍五入后逐字清晰错开）
    min_step = 0.02
    result: List[WordTiming] = []
    for i, u in enumerate(units):
        st = max(0.0, float(u["start"]))
        if result and st < result[-1].start + min_step:
            st = result[-1].start + min_step
            # 同步收紧前一字的结束时间，确保不倒挂
            if result[-1].end > st:
                result[-1].end = st
        en = max(st + min_step, float(u["end"]))
        if i + 1 < len(units):
            next_st = float(units[i + 1]["start"])
            if next_st >= st + min_step and en > next_st:
                en = next_st
        if duration_sec is not None and duration_sec > 0:
            max_t = max(0.0, float(duration_sec))
            st = min(st, max_t)
            en = min(max(en, st), max_t)
        result.append(WordTiming(start=st, end=en, text=u["text"]))

    return result


def build_ktv_lines(
    segments: Iterable[Dict[str, Any]],
    vocal_spans: Sequence[Tuple[float, float]] = (),
    duration_sec: Optional[float] = None,
    pause_gap_sec: float = 0.55,
    max_line_units: float = 20.0,
) -> List[KtvLyricLine]:
    """
    将 Whisper 识别出的 segments（含可选词级 timestamps）切分为节奏贴合、行长舒适的 KTV 歌词行，
    同时保留每行的逐字/逐词时间跨度 words，供增强型 LRC (<mm:ss.xx>) 渲染。
    """
    raw_lines: List[KtvLyricLine] = []

    def _flush(
        buf_start: Optional[float],
        buf_end: float,
        parts: List[str],
        word_tuples: List[Tuple[float, float, str]],
    ) -> None:
        if buf_start is None or not parts:
            return
        text = clean_lyric_line("".join(parts))
        if not text or is_hallucination_line(text):
            return
        word_timings: List[WordTiming] = []
        if word_tuples:
            word_timings = _expand_raw_words_to_char_timings(word_tuples, duration_sec=duration_sec)
            if word_timings:
                # 使用逐字展开后的精确起止与正文，确保纯文本与逐字标签 100% 对齐
                assembled = "".join(wt.text for wt in word_timings).strip()
                if assembled and not is_hallucination_line(assembled):
                    text = assembled
                    buf_start = word_timings[0].start
                    buf_end = max(buf_end, word_timings[-1].end)
                else:
                    word_timings = []
        raw_lines.append(
            KtvLyricLine(
                start=buf_start,
                end=max(buf_start, buf_end),
                text=text,
                words=word_timings,
            )
        )

    for seg in segments:
        seg_start = float(seg.get("start", 0.0) or 0.0)
        seg_end = float(seg.get("end", seg_start) or seg_start)
        words = seg.get("words")
        if isinstance(words, list) and len(words) > 0:
            buf_start: Optional[float] = None
            buf_end = seg_start
            buf_parts: List[str] = []
            buf_words: List[Tuple[float, float, str]] = []
            for w in words:
                w_text = str(w.get("word", "") or "")
                if not w_text.strip():
                    continue
                w_start = float(w.get("start", buf_end if buf_start is not None else seg_start) or 0.0)
                w_end = float(w.get("end", w_start) or w_start)

                if buf_start is not None:
                    gap = w_start - buf_end
                    cur_text = "".join(buf_parts)
                    cur_units = _effective_char_units(cur_text)
                    next_units = cur_units + _effective_char_units(w_text)
                    if gap >= pause_gap_sec or next_units > max_line_units:
                        _flush(buf_start, buf_end, buf_parts, buf_words)
                        buf_start = None
                        buf_parts = []
                        buf_words = []

                if buf_start is None:
                    buf_start = w_start
                buf_parts.append(w_text)
                buf_words.append((w_start, max(w_start, w_end), w_text))
                buf_end = max(buf_end, w_end)

                if _BREAK_PUNCT_RE.search(w_text.strip()) and _effective_char_units("".join(buf_parts)) >= 7.0:
                    _flush(buf_start, buf_end, buf_parts, buf_words)
                    buf_start = None
                    buf_parts = []
                    buf_words = []

            _flush(buf_start, buf_end, buf_parts, buf_words)
        else:
            seg_text = str(seg.get("text", "") or "")
            # 无词级时间戳时，若单段很长按标点做等比例拆行
            sub_chunks = [c.strip() for c in re.split(r"[，。！？；;]+", seg_text) if c.strip()]
            if len(sub_chunks) <= 1:
                _flush(seg_start, seg_end, [seg_text], [])
            else:
                total_len = max(1, sum(len(c) for c in sub_chunks))
                cur_t = seg_start
                span = max(0.0, seg_end - seg_start)
                for chunk in sub_chunks:
                    dt = span * (len(chunk) / float(total_len))
                    _flush(cur_t, cur_t + dt, [chunk], [])
                    cur_t += dt

    # 结合 Stage 2 人声发声区间过滤纯间奏幻觉，并按时间排序去重
    filtered: List[KtvLyricLine] = []
    for line in raw_lines:
        if vocal_spans and not overlaps_vocal_intervals(line.start, line.end, vocal_spans):
            continue
        clamped = max(0.0, line.start)
        if duration_sec is not None and duration_sec > 0:
            clamped = min(clamped, max(0.0, duration_sec - 0.1))
        filtered.append(
            KtvLyricLine(
                start=clamped,
                end=max(clamped, line.end),
                text=line.text,
                words=line.words,
            )
        )

    filtered.sort(key=lambda x: x.start)

    deduped: List[KtvLyricLine] = []
    for line in filtered:
        if deduped and abs(deduped[-1].start - line.start) < 0.08 and deduped[-1].text == line.text:
            continue
        deduped.append(line)
    return deduped


def split_segments_into_ktv_lines(
    segments: Iterable[Dict[str, Any]],
    vocal_spans: Sequence[Tuple[float, float]] = (),
    duration_sec: Optional[float] = None,
    pause_gap_sec: float = 0.55,
    max_line_units: float = 20.0,
) -> List[Tuple[float, str]]:
    """兼容旧调用方：返回 (start_sec, plain_text) 列表。"""
    return [
        (line.start, line.text)
        for line in build_ktv_lines(
            segments,
            vocal_spans=vocal_spans,
            duration_sec=duration_sec,
            pause_gap_sec=pause_gap_sec,
            max_line_units=max_line_units,
        )
    ]


def render_enhanced_line(line: KtvLyricLine) -> str:
    """将单行 KtvLyricLine 渲染为标准增强型 LRC 行：[mm:ss.xx]<mm:ss.xx>字<mm:ss.xx>字...<end>"""
    prefix = format_lrc_timestamp(line.start)
    if not line.words:
        return f"{prefix}{line.text}"
    parts: List[str] = [prefix]
    for wt in line.words:
        parts.append(f"{format_enhanced_timestamp(wt.start)}{wt.text}")
    # 追加行尾闭合时间戳，让播放器在唱完最后一个字时精准结束高亮，避免长间奏拖慢爬行
    last_end = max(line.words[-1].end, line.words[-1].start + 0.05)
    parts.append(format_enhanced_timestamp(last_end))
    return "".join(parts)


def render_lrc_document(
    lines: Sequence[Union[KtvLyricLine, Tuple[float, str]]],
    song_title: str = "",
    song_artist: str = "",
    enhanced: bool = True,
) -> str:
    out: List[str] = []
    if song_title and song_title.strip():
        out.append(f"[ti:{song_title.strip()}]")
    if song_artist and song_artist.strip():
        out.append(f"[ar:{song_artist.strip()}]")
    out.append("[by:VocalGenie AI ASR]")
    for item in lines:
        if isinstance(item, KtvLyricLine):
            if enhanced and item.words:
                out.append(render_enhanced_line(item))
            else:
                out.append(f"{format_lrc_timestamp(item.start)}{item.text}")
        else:
            st, txt = item
            out.append(f"{format_lrc_timestamp(st)}{txt}")
    return "\n".join(out) + "\n"


def resolve_asr_model_ref(repo_root: Path, model_name: str) -> Tuple[str, bool]:
    """
    解析 ASR 模型位置，返回 (model_ref, is_local_dir)。
    查找优先级：
      1) model_name 本身就是已存在的本地目录；
      2) 环境变量 VG_AGENT_WHISPER_MODEL_DIR 指向的目录（或其子目录 <model_name>）；
      3) 仓库离线目录 <repo_root>/assets/asr/<model_name> 或 faster-whisper-<model_name>；
      4) 回退为 HuggingFace / 镜像模型名（如 large-v3-turbo）。
    """
    clean_name = (model_name or DEFAULT_ASR_MODEL).strip() or DEFAULT_ASR_MODEL
    cand_direct = Path(clean_name)
    if cand_direct.is_dir() and (cand_direct / "model.bin").is_file():
        return str(cand_direct.resolve()), True

    env_dir = (os.environ.get("VG_AGENT_WHISPER_MODEL_DIR") or "").strip()
    if env_dir:
        ed = Path(env_dir)
        for sub in (ed, ed / clean_name, ed / f"faster-whisper-{clean_name}"):
            if sub.is_dir() and (sub / "model.bin").is_file():
                return str(sub.resolve()), True

    asr_root = Path(repo_root) / "assets" / "asr"
    for sub in (
        asr_root / clean_name,
        asr_root / f"faster-whisper-{clean_name}",
        asr_root / f"Systran--faster-whisper-{clean_name}",
    ):
        if sub.is_dir() and (sub / "model.bin").is_file():
            return str(sub.resolve()), True

    return clean_name, False


def list_local_asr_models(repo_root: Path) -> List[str]:
    """扫描本地离线目录（VG_AGENT_WHISPER_MODEL_DIR 及 assets/asr/*）下所有 CTranslate2 目录与 PyTorch .pt 权重。"""
    found: List[str] = []
    seen: set = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            found.append(name)

    def _scan_dir(base: Path) -> None:
        if not base.is_dir():
            return
        if (base / "model.bin").is_file():
            _add(base.name)
        try:
            for child in sorted(base.iterdir()):
                if child.name.startswith("_"):
                    continue
                if child.is_dir() and (child / "model.bin").is_file():
                    _add(child.name)
                elif child.is_file() and child.suffix.lower() == ".pt" and child.stat().st_size > 1024 * 1024:
                    _add(child.stem)
        except OSError:
            pass

    env_dir = (os.environ.get("VG_AGENT_WHISPER_MODEL_DIR") or "").strip()
    if env_dir:
        _scan_dir(Path(env_dir))
    _scan_dir(Path(repo_root) / "assets" / "asr")
    return found


def _has_openai_whisper_pkg() -> bool:
    try:
        import importlib.util
        spec = importlib.util.find_spec("whisper")
        if spec is None or not spec.origin:
            return False
        # 纯文件静态检查，避免在 Compute Agent 主进程 /api/v1/health 轮询时 import whisper/torch 导致常驻内存暴涨
        try:
            src_head = Path(spec.origin).read_text(encoding="utf-8", errors="ignore")[:4096]
            return "load_model" in src_head
        except Exception:
            return True
    except Exception:
        return False


def check_asr_status(repo_root: Path, model_name: str = DEFAULT_ASR_MODEL) -> Dict[str, Any]:
    """轻量检查算力机 ASR 可用性（兼容 openai-whisper PyTorch GPU 与 faster-whisper 双后端）。"""
    try:
        import importlib.util
        faster_ok = importlib.util.find_spec("faster_whisper") is not None
    except Exception:
        faster_ok = False
    openai_ok = _has_openai_whisper_pkg()
    pkg_ok = faster_ok or openai_ok
    backends: List[str] = []
    if openai_ok:
        backends.append("openai_whisper")
    if faster_ok:
        backends.append("faster_whisper")

    ct2_ref, ct2_local = resolve_asr_model_ref(repo_root, model_name)
    pt_ref, pt_local = resolve_pytorch_whisper_pt(repo_root, model_name)
    available_local = list_local_asr_models(repo_root)
    any_local = ct2_local or pt_local or len(available_local) > 0
    return {
        "installed": pkg_ok,
        "backends": backends,
        "model": model_name if (ct2_local or pt_local) else (available_local[0] if available_local else model_name),
        "local_ready": any_local,
        "available_local_models": available_local,
        "model_ref": pt_ref if pt_local else ct2_ref,
        "ready": bool(pkg_ok and (any_local or os.environ.get("VG_AGENT_AUTO_DOWNLOAD_ASR", "1").strip() == "1")),
    }


def _select_device_and_compute(device: str = "auto") -> Tuple[str, str]:
    ensure_windows_cuda_dll_dirs()
    pref = (device or "auto").strip().lower()
    has_cuda = False
    if pref in ("auto", "cuda"):
        try:
            import ctranslate2
            has_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False
        if not has_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    # 再次检查 ctranslate2（导入 torch 后 CUDA DLL 已加载到进程）
                    import ctranslate2
                    has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False
    if has_cuda and pref != "cpu":
        # float16 / int8_float16 兼顾 A100/RTX/Turing 显存占用（~1.5GB）与高精度
        compute_type = (os.environ.get("VG_AGENT_ASR_COMPUTE_TYPE") or "float16").strip()
        return "cuda", compute_type
    return "cpu", "int8"


def _choose_asr_backend(
    repo_root: Path,
    model_name: str,
    device: str = "auto",
    backend_pref: str = "auto",
) -> Tuple[str, bool, bool]:
    """
    智能选择 ASR 推理后端，返回 (backend, ct2_cuda_ok, torch_cuda_ok)：
    - CUDA 12 环境（ctranslate2 可见 GPU）且存在 CTranslate2 离线模型：优先 faster_whisper (cuda)；
    - CUDA 11.8 环境（torch 可见 GPU 而 ctranslate2 为 0）或存在本地 .pt 权重：优先 openai_whisper (torch GPU)，
      直接复用 myrvc 现有的 torch==2.7.1+cu118，零 CUDA 12 冲突；
    - 两者皆无 GPU 时按已安装与离线权重情况自动回退。
    """
    ensure_windows_cuda_dll_dirs()
    try:
        import importlib.util
        faster_ok = importlib.util.find_spec("faster_whisper") is not None
    except Exception:
        faster_ok = False
    openai_ok = _has_openai_whisper_pkg()

    explicit_pref = (backend_pref or "auto").strip().lower()
    pref_backend = explicit_pref if explicit_pref != "auto" else (os.environ.get("VG_AGENT_ASR_BACKEND") or "auto").strip().lower()
    pref_dev = (device or "auto").strip().lower()

    torch_cuda = False
    ct2_cuda = False
    if pref_dev != "cpu":
        try:
            import torch
            torch_cuda = bool(torch.cuda.is_available())
        except Exception:
            torch_cuda = False
        if faster_ok:
            try:
                import ctranslate2
                ct2_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                ct2_cuda = False

    if pref_backend in ("openai_whisper", "whisper", "pytorch") and openai_ok:
        return "openai_whisper", ct2_cuda, torch_cuda
    if pref_backend in ("faster_whisper", "ct2", "ctranslate2") and faster_ok:
        return "faster_whisper", ct2_cuda, torch_cuda

    _, ct2_local = resolve_asr_model_ref(repo_root, model_name)
    _, pt_local = resolve_pytorch_whisper_pt(repo_root, model_name)

    if faster_ok and ct2_cuda and (ct2_local or not pt_local):
        return "faster_whisper", ct2_cuda, torch_cuda
    if openai_ok and (torch_cuda or pt_local):
        return "openai_whisper", ct2_cuda, torch_cuda
    if faster_ok:
        return "faster_whisper", ct2_cuda, torch_cuda
    if openai_ok:
        return "openai_whisper", ct2_cuda, torch_cuda
    return "none", ct2_cuda, torch_cuda


def generate_lrc_from_vocal(
    repo_root: Path,
    dry_vocal_path: Path,
    out_lrc_path: Path,
    *,
    song_title: str = "",
    song_artist: str = "",
    custom_prompt: str = "",
    intervals_obj: Optional[Dict[str, Any]] = None,
    duration_sec: Optional[float] = None,
    model_name: str = DEFAULT_ASR_MODEL,
    backend_pref: str = "auto",
    language: str = "auto",
    beam_size: int = 5,
    enhanced_lrc: bool = True,
    pause_gap_sec: float = 0.55,
    max_line_units: float = 20.0,
    no_speech_threshold: float = 0.6,
    compression_ratio_threshold: float = 2.2,
    log_prob_threshold: float = -1.2,
    normalize_zh: bool = True,
    device: str = "auto",
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """
    对已分离纯干声执行 AI 歌词识别并写出增强型/标准 UTF-8 .lrc 文件：
    - cu118 环境自动使用 openai-whisper 复用现有 PyTorch CUDA 11.8 GPU；
    - cu12 环境自动使用 faster-whisper (CTranslate2 CUDA 12 GPU)；
    - 内置完整异常隔离：依赖缺失或推理异常均优雅返回 fallback，绝不阻断伴奏与 .vgfeat 交付。
    """
    t0 = time.perf_counter()

    def _report(msg: str, pct: int) -> None:
        if progress_cb:
            try:
                progress_cb(msg, pct)
            except Exception:
                pass

    if not dry_vocal_path.is_file():
        return {
            "status": "unavailable_fallback",
            "reason": f"纯干声文件不存在: {dry_vocal_path}",
            "lrc_path": None,
            "line_count": 0,
            "language": "",
            "elapsed_sec": 0.0,
        }

    backend, ct2_cuda, torch_cuda = _choose_asr_backend(
        repo_root, model_name, device=device, backend_pref=backend_pref
    )
    if backend == "none":
        return {
            "status": "unavailable_fallback",
            "reason": "未安装 openai-whisper 或 faster-whisper（请运行 install-asr-lrc-model.bat 安装）",
            "lrc_path": None,
            "line_count": 0,
            "language": "",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    allow_download = os.environ.get("VG_AGENT_AUTO_DOWNLOAD_ASR", "1").strip() == "1"
    norm_lang = (language or "auto").strip().lower()
    whisper_lang = _resolve_compatible_whisper_lang(model_name, norm_lang)
    safe_beam = max(1, min(8, int(beam_size or 5)))
    safe_pause = max(0.15, min(3.0, float(pause_gap_sec)))
    safe_line_units = max(6.0, min(60.0, float(max_line_units)))
    safe_no_speech = max(0.05, min(0.99, float(no_speech_threshold)))
    safe_comp_ratio = max(1.1, min(5.0, float(compression_ratio_threshold)))
    safe_log_prob = max(-5.0, min(0.0, float(log_prob_threshold)))
    base_prompt = build_singing_prompt(song_title, song_artist, norm_lang)
    extra_prompt = (custom_prompt or "").strip()
    prompt = f"{base_prompt} {extra_prompt}".strip() if extra_prompt else base_prompt
    spans = parse_vocal_interval_spans(intervals_obj)

    model = None
    dev = "cpu"
    compute_type = "fp32"
    raw_segments: List[Dict[str, Any]] = []
    detected_lang = norm_lang

    try:
        if backend == "openai_whisper":
            import warnings
            warnings.filterwarnings("ignore", category=FutureWarning, module="whisper")
            import whisper  # type: ignore[import-not-found]

            pt_ref, pt_local = resolve_pytorch_whisper_pt(repo_root, model_name)
            asr_root = Path(repo_root) / "assets" / "asr"
            if not pt_local:
                if not allow_download:
                    return {
                        "status": "unavailable_fallback",
                        "reason": f"未在 assets/asr/ 找到离线 PyTorch Whisper 权重 '{model_name}.pt' 且已禁止自动下载",
                        "lrc_path": None,
                        "line_count": 0,
                        "language": "",
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
                _report(f"首次下载 PyTorch Whisper 模型 ({model_name})...", 87)
                pt_ref = download_pytorch_whisper_pt(model_name, asr_root)

            use_cuda = (device != "cpu") and torch_cuda
            dev = "cuda" if use_cuda else "cpu"
            compute_type = "fp16" if use_cuda else "fp32"
            _report(f"加载 PyTorch Whisper 模型 ({model_name} / {dev}:{compute_type})...", 88)
            model = whisper.load_model(pt_ref, device=dev, download_root=str(asr_root))

            _report("正在复用现有 PyTorch GPU 识别纯干声逐字歌词...", 90)
            audio_16k = _load_audio_16k_mono_float32(dry_vocal_path, vocal_spans=spans)
            result = model.transcribe(
                audio_16k,
                language=whisper_lang,
                task="transcribe",
                beam_size=safe_beam,
                initial_prompt=prompt,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=safe_no_speech,
                compression_ratio_threshold=safe_comp_ratio,
                logprob_threshold=safe_log_prob,
                fp16=use_cuda,
                verbose=False,
            )
            detected_lang = str(result.get("language") or norm_lang)
            for seg in result.get("segments") or []:
                word_list = []
                for w in seg.get("words") or []:
                    raw_w = str(w.get("word", "") or "")
                    w_txt = normalize_chinese_script(raw_w, detected_lang) if normalize_zh else raw_w
                    word_list.append({
                        "start": float(w.get("start", seg.get("start", 0.0)) or 0.0),
                        "end": float(w.get("end", seg.get("end", 0.0)) or 0.0),
                        "word": w_txt,
                    })
                raw_s = str(seg.get("text", "") or "")
                seg_txt = normalize_chinese_script(raw_s, detected_lang) if normalize_zh else raw_s
                raw_segments.append({
                    "start": float(seg.get("start", 0.0) or 0.0),
                    "end": float(seg.get("end", 0.0) or 0.0),
                    "text": seg_txt,
                    "words": word_list,
                })
        else:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            if not os.environ.get("HF_ENDPOINT") and os.environ.get("VG_AGENT_USE_HF_MIRROR", "1").strip() != "0":
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

            model_ref, is_local = resolve_asr_model_ref(repo_root, model_name)
            if not is_local and not allow_download:
                return {
                    "status": "unavailable_fallback",
                    "reason": f"未在 assets/asr/ 找到离线 ASR 模型 '{model_name}' 且已禁止自动下载",
                    "lrc_path": None,
                    "line_count": 0,
                    "language": "",
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }

            asr_cache_dir = Path(repo_root) / "assets" / "asr" / "_hf_cache"
            asr_cache_dir.mkdir(parents=True, exist_ok=True)
            dev, compute_type = _select_device_and_compute(device)

            _report(f"加载 Faster-Whisper 模型 ({model_name} / {dev}:{compute_type})...", 88)
            try:
                model = WhisperModel(
                    model_ref,
                    device=dev,
                    compute_type=compute_type,
                    download_root=None if is_local else str(asr_cache_dir),
                    local_files_only=is_local,
                )
            except Exception:
                if dev == "cuda":
                    try:
                        model = WhisperModel(
                            model_ref,
                            device="cuda",
                            compute_type="int8_float16",
                            download_root=None if is_local else str(asr_cache_dir),
                            local_files_only=is_local,
                        )
                        compute_type = "int8_float16"
                    except Exception:
                        model = WhisperModel(
                            model_ref,
                            device="cpu",
                            compute_type="int8",
                            download_root=None if is_local else str(asr_cache_dir),
                            local_files_only=is_local,
                        )
                        dev, compute_type = "cpu", "int8"
                else:
                    raise

            _report("正在从已分离纯干声 AI 识别歌词与时间戳...", 90)
            seg_iter, info = model.transcribe(
                str(dry_vocal_path),
                language=whisper_lang,
                task="transcribe",
                beam_size=safe_beam,
                initial_prompt=prompt,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 220},
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=safe_no_speech,
                compression_ratio_threshold=safe_comp_ratio,
                log_prob_threshold=safe_log_prob,
            )
            detected_lang = str(getattr(info, "language", "") or norm_lang)
            for seg in seg_iter:
                word_list = []
                if getattr(seg, "words", None):
                    for w in seg.words:
                        raw_w = str(getattr(w, "word", "") or "")
                        w_txt = normalize_chinese_script(raw_w, detected_lang) if normalize_zh else raw_w
                        word_list.append({
                            "start": float(getattr(w, "start", seg.start) or 0.0),
                            "end": float(getattr(w, "end", seg.end) or 0.0),
                            "word": w_txt,
                        })
                raw_s = str(getattr(seg, "text", "") or "")
                seg_txt = normalize_chinese_script(raw_s, detected_lang) if normalize_zh else raw_s
                raw_segments.append({
                    "start": float(getattr(seg, "start", 0.0) or 0.0),
                    "end": float(getattr(seg, "end", 0.0) or 0.0),
                    "text": seg_txt,
                    "words": word_list,
                })

        ktv_lines = build_ktv_lines(
            raw_segments,
            vocal_spans=spans,
            duration_sec=duration_sec,
            pause_gap_sec=safe_pause,
            max_line_units=safe_line_units,
        )
        if not ktv_lines:
            return {
                "status": "empty_fallback",
                "reason": "纯干声中未识别出有效歌词文本（可能为纯伴奏/器乐曲）",
                "lrc_path": None,
                "line_count": 0,
                "language": detected_lang,
                "backend": backend,
                "enhanced": bool(enhanced_lrc),
                "device": f"{dev}:{compute_type}",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        has_word_tags = bool(enhanced_lrc and any(ln.words for ln in ktv_lines))
        lrc_text = render_lrc_document(
            ktv_lines,
            song_title=song_title,
            song_artist=song_artist,
            enhanced=enhanced_lrc,
        )
        out_lrc_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_lrc = out_lrc_path.with_suffix(".lrc.tmp")
        tmp_lrc.write_text(lrc_text, encoding="utf-8", newline="\n")
        tmp_lrc.replace(out_lrc_path)
        elapsed = round(time.perf_counter() - t0, 2)
        fmt_label = "增强逐字 LRC" if has_word_tags else "标准 LRC"
        _report(f"AI 歌词生成完成（{backend}/{dev}:{compute_type}，{fmt_label}，{len(ktv_lines)} 行，耗时 {elapsed}s）", 93)
        return {
            "status": "generated",
            "reason": "",
            "lrc_path": str(out_lrc_path),
            "line_count": len(ktv_lines),
            "backend": backend,
            "enhanced": has_word_tags,
            "language": detected_lang,
            "model": model_name,
            "device": f"{dev}:{compute_type}",
            "elapsed_sec": elapsed,
        }
    except Exception as exc:
        return {
            "status": "error_fallback",
            "reason": f"AI 歌词识别异常已自动跳过（不影响伴奏与 .vgfeat 交付）：{type(exc).__name__}: {exc}",
            "lrc_path": None,
            "line_count": 0,
            "language": "",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        if model is not None:
            del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
