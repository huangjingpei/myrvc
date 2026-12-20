#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立子进程 CLI：执行「原曲 -> 4 阶段人声/伴奏分离 -> 48kHz 伴奏编码 -> .vgfeat + vocal_intervals.json」。
单次任务跑完即退出进程，确保 GPU 显存、宿主机内存与文件句柄 100% 彻底归零无泄露。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("RVC_CUDA_GRAPH", "0")

from compute_agent.roformer_separator import (
    RoformerSeparationConfig,
    RoformerVocalSeparator,
)
from compute_agent.song_separator import (
    CleanSeparationConfig,
    CleanVocalSeparator,
    INTERNAL_SAMPLE_RATE,
    load_audio_48k_stereo,
)
from compute_agent.vgfeat_extractor import extract_vgfeat_and_intervals
from compute_agent.lrc_generator import DEFAULT_ASR_MODEL, generate_lrc_from_vocal


def _emit_stage(stage: str, pct: int, message: str) -> None:
    print(f"[MEDIA_STAGE] {stage} | {int(pct)} | {message}", flush=True)


def _find_ffmpeg(repo_root: Path) -> Optional[str]:
    for cand in (repo_root / "ffmpeg.exe", repo_root / "ffmpeg"):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg")


def _encode_audio_mp3(
    wav_path: Path,
    mp3_path: Path,
    bitrate_kbps: int,
    ffmpeg_bin: Optional[str],
) -> Tuple[Path, str]:
    if not ffmpeg_bin:
        return wav_path, ".wav"
    br = max(128, min(320, int(bitrate_kbps)))
    tmp_mp3 = mp3_path.with_suffix(".mp3.tmp")
    tmp_mp3.unlink(missing_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-ar",
        str(INTERNAL_SAMPLE_RATE),
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        f"{br}k",
        "-write_xing",
        "1",
        "-f",
        "mp3",
        str(tmp_mp3),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if res.returncode != 0 or not tmp_mp3.is_file() or tmp_mp3.stat().st_size == 0:
        tmp_mp3.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg 编码 MP3 失败 (exit={res.returncode}): {(res.stderr or '').strip()[:400]}")
    tmp_mp3.replace(mp3_path)
    return mp3_path, ".mp3"


def _probe_decoded_frames_48k(audio_path: Path, fallback_frames: int) -> int:
    try:
        info = sf.info(str(audio_path))
        if info.frames > 0 and info.samplerate > 0:
            if info.samplerate == INTERNAL_SAMPLE_RATE:
                return int(info.frames)
            return int(round(info.frames * float(INTERNAL_SAMPLE_RATE) / float(info.samplerate)))
    except Exception:
        pass
    return int(fallback_frames)


def _decode_source_48k(source_path: Path, work_dir: Path, ffmpeg_bin: Optional[str]) -> np.ndarray:
    try:
        return load_audio_48k_stereo(source_path)
    except Exception:
        if not ffmpeg_bin:
            raise
        decoded_wav = work_dir / "source_48k_decoded.wav"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_path),
            "-ar",
            str(INTERNAL_SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(decoded_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if res.returncode != 0 or not decoded_wav.is_file():
            raise RuntimeError(f"ffmpeg 解码原曲失败: {(res.stderr or '').strip()[:400]}")
        try:
            return load_audio_48k_stereo(decoded_wav)
        finally:
            decoded_wav.unlink(missing_ok=True)


def run_pipeline(
    repo_root: Path,
    source_path: Path,
    out_dir: Path,
    cfg_dict: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_dir = out_dir.parent / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _find_ffmpeg(repo_root)

    separator_engine = str(
        cfg_dict.get("separatorEngine", cfg_dict.get("separator_engine", "mdx_multistage")) or "mdx_multistage"
    ).strip().lower()
    if separator_engine not in ("mdx_multistage", "roformer_multistage"):
        separator_engine = "mdx_multistage"

    preset = str(cfg_dict.get("mdxPreset", cfg_dict.get("preset", "natural")) or "natural").strip().lower()
    if preset not in ("natural", "dry", "pure_voc_ft"):
        preset = "natural"
    if preset == "pure_voc_ft":
        # pure_voc_ft 预设语义为单阶段纯净人声，不执行去和声与去混响，防止前端默认 true 覆盖预设意图
        use_karaoke = False
        use_dereverb = False
    else:
        use_karaoke = bool(cfg_dict.get("useKaraoke", cfg_dict.get("use_karaoke", True)))
        use_dereverb = bool(cfg_dict.get("useDereverb", cfg_dict.get("use_dereverb", True)))
    overlap = max(0.25, min(0.875, float(cfg_dict.get("mdxOverlap", cfg_dict.get("overlap", 0.5)))))
    denoise_mdx = bool(cfg_dict.get("denoiseMdx", cfg_dict.get("denoise_mdx", False)))
    gate_db = max(-60.0, min(-20.0, float(cfg_dict.get("mdxGateDb", cfg_dict.get("gate_threshold_db", -42.0)))))
    accomp_supp_db = max(-36.0, min(0.0, float(cfg_dict.get("accompSuppressionDb", -12.0))))
    accomp_mode = str(cfg_dict.get("accompMode", "inst_hq3") or "inst_hq3").strip().lower()
    backing_mix = max(0.0, min(0.5, float(cfg_dict.get("backingMixRatio", 0.0))))
    bitrate_kbps = max(128, min(320, int(cfg_dict.get("accompBitrateKbps", 320))))
    gpu_mem_limit_mb = max(1024, min(32768, int(cfg_dict.get("ortGpuMemLimitMb", 6144))))
    keep_dry_vocal = bool(cfg_dict.get("keepDryVocalInStorage", True))
    auto_generate_lrc = bool(cfg_dict.get("autoGenerateLrc", cfg_dict.get("auto_generate_lrc", True)))
    lrc_enhanced_format = bool(cfg_dict.get("lrcEnhancedFormat", cfg_dict.get("lrc_enhanced_format", True)))
    skip_auto_lrc = bool(cfg_dict.get("skipAutoLrc", cfg_dict.get("skip_auto_lrc", False)))
    lrc_asr_model = str(cfg_dict.get("lrcAsrModel", cfg_dict.get("lrc_asr_model", DEFAULT_ASR_MODEL)) or DEFAULT_ASR_MODEL).strip()
    lrc_asr_language = str(cfg_dict.get("lrcAsrLanguage", cfg_dict.get("lrc_asr_language", "auto")) or "auto").strip().lower()
    lrc_asr_beam_size = max(1, min(8, int(cfg_dict.get("lrcAsrBeamSize", cfg_dict.get("lrc_asr_beam_size", 5)) or 5)))
    song_title = str(cfg_dict.get("songTitle", cfg_dict.get("song_title", "")) or "").strip()
    song_artist = str(cfg_dict.get("songArtist", cfg_dict.get("song_artist", "")) or "").strip()
    auto_download = os.environ.get("VG_AGENT_AUTO_DOWNLOAD_SEP_MODELS", "0").strip() == "1"

    _emit_stage("SEPARATING", 12, f"解码原曲并重采样至 48 kHz: {source_path.name}")
    stereo_48k = _decode_source_48k(source_path, work_dir, ffmpeg_bin)
    source_frames_48k = int(stereo_48k.shape[0])
    dur_sec = source_frames_48k / float(INTERNAL_SAMPLE_RATE)
    if dur_sec < 10.0 or dur_sec > 900.0:
        raise ValueError(f"原曲时长超出允许范围（10s~15min），当前 {dur_sec:.1f}s")

    def _on_sep_progress(msg: str) -> None:
        pct = 20
        if "Stage 1" in msg:
            pct = 18
        elif "Stage 2" in msg:
            pct = 36
        elif "Stage 3" in msg:
            pct = 48
        elif "Stage 4" in msg:
            pct = 56
        _emit_stage("SEPARATING", pct, msg)

    if separator_engine == "roformer_multistage":
        rf_cfg = RoformerSeparationConfig.from_dict(cfg_dict)
        separator: Any = RoformerVocalSeparator(
            repo_root=repo_root,
            device="auto",
            gpu_id=0,
            auto_download=auto_download,
        )
        try:
            res = separator.separate_audio(
                stereo_48k,
                INTERNAL_SAMPLE_RATE,
                config=rf_cfg,
                progress_cb=_on_sep_progress,
            )
        finally:
            separator.release_all()
            del separator, stereo_48k
            gc.collect()
    else:
        sep_model_dir = repo_root / "assets" / "separation"
        sep_cfg = CleanSeparationConfig.from_preset(
            preset,
            extract_accompaniment=True,
            use_karaoke=use_karaoke,
            use_dereverb=use_dereverb,
            overlap=overlap,
            denoise_mdx=denoise_mdx,
            gate_threshold_db=gate_db,
            accomp_residual_suppression_db=accomp_supp_db,
        )
        separator = CleanVocalSeparator(
            model_dir=sep_model_dir,
            device="auto",
            gpu_id=0,
            threads=max(1, min(4, os.cpu_count() or 2)),
            auto_download=auto_download,
            preload=False,
            gpu_mem_limit_mb=gpu_mem_limit_mb,
            release_after_stage=True,
        )
        try:
            res = separator.separate_audio(
                stereo_48k,
                INTERNAL_SAMPLE_RATE,
                config=sep_cfg,
                progress_cb=_on_sep_progress,
            )
        finally:
            separator.release_all()
            del separator, stereo_48k
            gc.collect()

    accomp_48k = res.accompaniment
    if accomp_48k is None:
        raise RuntimeError("分离未产出伴奏轨")

    if accomp_mode == "inst_plus_backing" and backing_mix > 0.001 and res.backing_vocals is not None:
        n_mix = min(len(accomp_48k), len(res.backing_vocals))
        mixed = accomp_48k[:n_mix].astype(np.float32) + float(backing_mix) * res.backing_vocals[:n_mix].astype(np.float32)
        peak = float(np.max(np.abs(mixed)))
        ceil_val = float(10.0 ** (-1.0 / 20.0))  # -1.0 dBFS 峰值保护
        if peak > ceil_val:
            mixed = mixed * (ceil_val / peak)
        accomp_48k = mixed

    # 写出临时 48kHz WAV 供编码与 .vgfeat 提取
    accomp_wav = work_dir / "accomp_48k.wav"
    vocal_wav = work_dir / "clean_vocal_48k.wav"
    sf.write(str(accomp_wav), np.clip(accomp_48k, -1.0, 1.0).astype(np.float32), INTERNAL_SAMPLE_RATE, subtype="FLOAT")
    sf.write(str(vocal_wav), np.clip(res.clean_vocals, -1.0, 1.0).astype(np.float32), INTERNAL_SAMPLE_RATE, subtype="FLOAT")
    sep_timings = dict(res.timings_sec)
    sep_providers = dict(res.providers)
    del res, accomp_48k
    gc.collect()

    _emit_stage("ENCODING", 60, f"编码 48 kHz 伴奏轨 (mode={accomp_mode}, {bitrate_kbps} kbps)...")
    accomp_out, accomp_ext = _encode_audio_mp3(accomp_wav, out_dir / "accomp.mp3", bitrate_kbps, ffmpeg_bin)
    if accomp_ext == ".wav":
        target_wav = out_dir / "accomp.wav"
        shutil.copy2(str(accomp_wav), str(target_wav))
        accomp_out = target_wav
    accomp_wav.unlink(missing_ok=True)

    # 统一 48kHz 帧数基准（对齐解码后伴奏帧长，避免 MP3 编解码偏移导致唱偏拍）
    final_frames_48k = source_frames_48k
    if accomp_ext == ".wav":
        final_frames_48k = _probe_decoded_frames_48k(accomp_out, source_frames_48k)

    clean_vocal_out: Optional[Path] = None
    if keep_dry_vocal:
        cv_target = out_dir / "clean_vocal.mp3"
        cv_encoded, cv_ext = _encode_audio_mp3(vocal_wav, cv_target, bitrate_kbps, ffmpeg_bin)
        if cv_ext == ".mp3":
            clean_vocal_out = cv_encoded

    _emit_stage("EXTRACTING_VGFEAT", 66, "开始提取全精度 .vgfeat 与人声发声区间 intervals.json...")
    vf_path = out_dir / "features.vgfeat"
    iv_path = out_dir / "intervals.json"
    vf_info = extract_vgfeat_and_intervals(
        repo_root=repo_root,
        dry_vocal_path=vocal_wav,
        out_vgfeat_path=vf_path,
        out_intervals_path=iv_path,
        target_frames_48k=final_frames_48k,
        device="auto",
        gpu_id=0,
        gpu_mem_limit_mb=gpu_mem_limit_mb,
        rms_gate_db=gate_db,
        progress_cb=lambda m, p: _emit_stage("EXTRACTING_VGFEAT", p, m),
    )

    # Stage 2.5：基于已分离纯干声 + intervals.json 执行非阻断 AI 歌词识别（已有精校歌词或关闭开关则直接跳过）
    lrc_path = out_dir / "lyrics.lrc"
    lrc_info: Dict[str, Any]
    if skip_auto_lrc:
        lrc_info = {"status": "skipped_existing", "reason": "母带已存在精校歌词，跳过 AI 识别", "lrc_path": None, "line_count": 0, "language": "", "elapsed_sec": 0.0}
    elif not auto_generate_lrc:
        lrc_info = {"status": "skipped_disabled", "reason": "后台已关闭自动生成歌词开关", "lrc_path": None, "line_count": 0, "language": "", "elapsed_sec": 0.0}
    else:
        intervals_obj = None
        if iv_path.is_file():
            try:
                intervals_obj = json.loads(iv_path.read_text(encoding="utf-8"))
            except Exception:
                intervals_obj = None
        lrc_info = generate_lrc_from_vocal(
            repo_root=repo_root,
            dry_vocal_path=vocal_wav,
            out_lrc_path=lrc_path,
            song_title=song_title,
            song_artist=song_artist,
            intervals_obj=intervals_obj,
            duration_sec=float(vf_info.get("duration_sec") or dur_sec),
            model_name=lrc_asr_model,
            language=lrc_asr_language,
            beam_size=lrc_asr_beam_size,
            enhanced_lrc=lrc_enhanced_format,
            device="auto",
            progress_cb=lambda m, p: _emit_stage("EXTRACTING_VGFEAT", p, m),
        )
        if lrc_info.get("status") != "generated" and lrc_info.get("reason"):
            print(f"[MEDIA_LRC_WARN] {lrc_info['reason']}", flush=True)

    vocal_wav.unlink(missing_ok=True)

    meta = {
        "separator_engine": separator_engine,
        "preset": preset,
        "accomp_mode": accomp_mode,
        "backing_mix_ratio": backing_mix if accomp_mode == "inst_plus_backing" else 0.0,
        "accomp_filename": accomp_out.name,
        "accomp_ext": accomp_ext,
        "accomp_size_bytes": int(accomp_out.stat().st_size),
        "vgfeat_filename": vf_path.name,
        "vgfeat_size_bytes": int(vf_path.stat().st_size),
        "vgfeat_backend": vf_info["backend"],
        "intervals_filename": iv_path.name,
        "interval_count": vf_info["interval_count"],
        "clean_vocal_filename": clean_vocal_out.name if clean_vocal_out else None,
        "lrc_filename": lrc_path.name if lrc_info.get("status") == "generated" and lrc_path.is_file() else None,
        "lrc_status": lrc_info.get("status", "skipped"),
        "lrc_enhanced": bool(lrc_info.get("enhanced", False)),
        "lrc_line_count": int(lrc_info.get("line_count", 0) or 0),
        "lrc_language": str(lrc_info.get("language", "") or ""),
        "lrc_elapsed_sec": float(lrc_info.get("elapsed_sec", 0.0) or 0.0),
        "lrc_reason": str(lrc_info.get("reason", "") or ""),
        "sample_rate": INTERNAL_SAMPLE_RATE,
        "duration_frames": int(vf_info["total_frames_48k"]),
        "duration_sec": vf_info["duration_sec"],
        "voiced_ratio": vf_info["voiced_ratio"],
        "separation_timings": {k: round(float(v), 2) for k, v in sep_timings.items()},
        "separation_providers": sep_providers,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path = out_dir / "meta.json"
    tmp_meta = out_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)
    _emit_stage("EXTRACTING_VGFEAT", 94, f"分离与 .vgfeat 完成，总耗时 {meta['total_elapsed_sec']}s")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="VocalGenie myrvc 歌曲分离 + .vgfeat 流水线 CLI")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    meta = run_pipeline(_REPO_ROOT, args.source.resolve(), args.out.resolve(), cfg)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
