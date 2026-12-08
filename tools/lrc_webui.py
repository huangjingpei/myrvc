# -*- coding: utf-8 -*-
"""
RVC WebUI（端口 7897）独立「AI 智能识别歌词」操作界面模块（Gradio 3.14 兼容）。

核心能力：
1. 指定单个音频文件（浏览器上传 MP3/WAV/FLAC/M4A 或直接填写算力机本地路径，支持自动解析「歌手 - 歌名」）；
2. 可选先执行 MDX-Net 纯干声分离（输入带伴奏原曲时大幅提升识别准确率；输入已分离干声可关闭直出）；
3. 支持自由选择识别后端（auto / openai_whisper / faster_whisper）、Whisper 模型（large-v3-turbo / large-v3 / medium / small / base / tiny）、
   运行设备、语种、输出格式（增强型逐字 LRC <mm:ss.xx> / 标准行级 LRC）以及断句/静音/幻觉等高级调优参数；
4. 实时展示运行状态与耗时，同时提供 LRC 原文编辑预览、去标签纯文本校对预览与一键下载 .lrc 文件；
5. 推理完成后自动释放 GPU 显存，不长期占用训练或切歌车道显存。
"""
from __future__ import annotations

import gc
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from compute_agent.lrc_generator import (
    DEFAULT_ASR_MODEL,
    SUPPORTED_ASR_MODELS,
    check_asr_status,
    generate_lrc_from_vocal,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_LINE_TS_RE = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]")
_WORD_TS_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_META_LINE_RE = re.compile(r"^\[(ti|ar|al|by|offset|re|ve|length|id):.*\]$", re.IGNORECASE)
_BAD_FS_CHARS_RE = re.compile(r'[\\/:*?"<>|]+')

LRC_FORMAT_ENHANCED = "增强型逐字 LRC (<mm:ss.xx>)"
LRC_FORMAT_PLAIN = "标准行级 LRC ([mm:ss.xx])"


def strip_lrc_to_plain_text(lrc_text: str) -> str:
    """将增强型/标准 LRC 转为去时间戳的纯文本歌词，方便在 WebUI 中快速肉眼校对错别字。"""
    if not lrc_text:
        return ""
    out: List[str] = []
    for raw in lrc_text.splitlines():
        s = raw.strip()
        if not s or _META_LINE_RE.match(s):
            continue
        s = _LINE_TS_RE.sub("", s)
        s = _WORD_TS_RE.sub("", s).strip()
        if s:
            out.append(s)
    return "\n".join(out)


def infer_title_artist_from_filename(audio_path: Path) -> Tuple[str, str]:
    """从类似「云朵 - 化风行万里.mp3」的文件名中推测 (song_title, song_artist)。"""
    stem = audio_path.stem.strip()
    if not stem:
        return "", ""
    for sep in (" - ", " – ", " — ", "-"):
        if sep in stem:
            left, right = stem.split(sep, 1)
            left = left.strip()
            right = right.strip()
            if left and right:
                return right, left
    return stem, ""


def get_asr_env_summary(repo_root: Path = REPO_ROOT) -> str:
    """生成算力机当前 ASR 后端、GPU 与离线模型状态摘要，显示在 WebUI 顶部。"""
    st = check_asr_status(repo_root)
    backends = st.get("backends") or []
    local_models = st.get("available_local_models") or []
    torch_cuda_desc = "未检测到 PyTorch CUDA"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            torch_cuda_desc = f"{gpu_name} (torch {torch.__version__}, CUDA {torch.version.cuda})"
        else:
            torch_cuda_desc = f"CPU 模式 (torch {torch.__version__})"
    except Exception:
        pass

    backend_str = " / ".join(backends) if backends else "未安装（请先运行 install-asr-lrc-model.bat）"
    model_str = "、".join(local_models) if local_models else "暂无离线权重（首次识别将自动从国内源下载）"
    return (
        f"可用 ASR 后端：{backend_str}\n"
        f"当前计算设备：{torch_cuda_desc}\n"
        f"本地离线模型（assets/asr/）：{model_str}"
    )


def _find_ffmpeg(repo_root: Path) -> Optional[str]:
    for cand in (repo_root / "ffmpeg.exe", repo_root / "ffmpeg"):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg")


def _decode_to_48k_wav(src_path: Path, dst_wav: Path, repo_root: Path) -> float:
    """将任意 MP3/WAV/FLAC/M4A 音频解码为 48kHz float32 WAV，返回时长（秒）。"""
    import numpy as np
    import soundfile as sf

    ffmpeg_bin = _find_ffmpeg(repo_root)
    try:
        from compute_agent.song_separator import INTERNAL_SAMPLE_RATE, load_audio_48k_stereo
        audio = load_audio_48k_stereo(src_path)
        sf.write(str(dst_wav), np.clip(audio, -1.0, 1.0).astype(np.float32), INTERNAL_SAMPLE_RATE, subtype="FLOAT")
        return float(audio.shape[0]) / float(INTERNAL_SAMPLE_RATE)
    except Exception:
        if not ffmpeg_bin:
            raise
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(dst_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if res.returncode != 0 or not dst_wav.is_file():
            raise RuntimeError(f"FFmpeg 解码音频失败：{(res.stderr or '').strip()[:300]}")
        info = sf.info(str(dst_wav))
        return float(info.frames) / float(info.samplerate or 48000)


def _separate_clean_vocal_for_asr(
    src_path: Path,
    work_dir: Path,
    sep_preset: str,
    repo_root: Path,
) -> Tuple[Path, float, Optional[Dict[str, Any]], float]:
    """使用现有 MDX-Net 分离器提取纯人声 clean_vocal_48k.wav，同时粗算能量人声区间用于去前奏幻觉。"""
    import numpy as np
    import soundfile as sf
    from compute_agent.song_separator import (
        CleanSeparationConfig,
        CleanVocalSeparator,
        INTERNAL_SAMPLE_RATE,
    )

    t0 = time.perf_counter()
    decoded_wav = work_dir / "source_48k.wav"
    dur_sec = _decode_to_48k_wav(src_path, decoded_wav, repo_root)
    stereo_48k, _ = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
    decoded_wav.unlink(missing_ok=True)

    preset = (sep_preset or "natural").strip().lower()
    if preset not in ("natural", "dry", "pure_voc_ft"):
        preset = "natural"
    use_karaoke = preset != "pure_voc_ft"
    use_dereverb = preset != "pure_voc_ft"
    sep_cfg = CleanSeparationConfig.from_preset(
        preset,
        extract_accompaniment=False,
        use_karaoke=use_karaoke,
        use_dereverb=use_dereverb,
    )
    sep = CleanVocalSeparator(
        model_dir=repo_root / "assets" / "separation",
        device="auto",
        gpu_id=0,
        threads=max(1, min(4, os.cpu_count() or 2)),
        auto_download=False,
        preload=False,
        gpu_mem_limit_mb=6144,
        release_after_stage=True,
    )
    try:
        res = sep.separate_audio(stereo_48k, INTERNAL_SAMPLE_RATE, config=sep_cfg)
        clean_voc = np.clip(res.clean_vocals, -1.0, 1.0).astype(np.float32)
    finally:
        sep.release_all()
        del sep, stereo_48k
        gc.collect()

    vocal_wav = work_dir / "clean_vocal_48k.wav"
    sf.write(str(vocal_wav), clean_voc, INTERNAL_SAMPLE_RATE, subtype="FLOAT")

    # 轻量 RMS 能量包络生成人声区间 intervals_obj，帮助 Whisper 过滤纯前奏/长间奏幻觉
    mono = clean_voc.mean(axis=1) if clean_voc.ndim > 1 else clean_voc
    frame_step = int(INTERNAL_SAMPLE_RATE * 0.05)  # 50ms 窗
    intervals: List[Dict[str, int]] = []
    if mono.size >= frame_step:
        n_win = mono.size // frame_step
        reshaped = mono[: n_win * frame_step].reshape(n_win, frame_step)
        rms = np.sqrt(np.mean(reshaped * reshaped, axis=1) + 1e-12)
        active = rms >= 0.008  # ~ -42 dBFS
        start_idx: Optional[int] = None
        for idx, flag in enumerate(active):
            if flag and start_idx is None:
                start_idx = idx
            elif not flag and start_idx is not None:
                intervals.append({
                    "begin_frame": start_idx * frame_step,
                    "end_frame": idx * frame_step,
                })
                start_idx = None
        if start_idx is not None:
            intervals.append({
                "begin_frame": start_idx * frame_step,
                "end_frame": n_win * frame_step,
            })

    del clean_voc, mono
    gc.collect()
    intervals_obj = {"vocal_intervals": intervals} if intervals else None
    return vocal_wav, dur_sec, intervals_obj, round(time.perf_counter() - t0, 2)


def _resolve_input_audio_path(uploaded_file: Any, path_text: str) -> Tuple[Optional[Path], str]:
    raw_path = (path_text or "").strip().strip('"').strip("'")
    if raw_path:
        p = Path(raw_path)
        if not p.is_file():
            return None, f"指定的服务器本地音频文件不存在：{p}"
        return p.resolve(), ""
    if uploaded_file is not None:
        fpath = getattr(uploaded_file, "name", None) or (str(uploaded_file) if isinstance(uploaded_file, (str, Path)) else "")
        if fpath:
            p = Path(fpath)
            if p.is_file():
                return p.resolve(), ""
    return None, "请先上传一个 MP3/WAV/FLAC 音频文件，或填写服务器本地音频路径。"


def run_webui_lrc_recognition(
    uploaded_file: Any,
    local_audio_path: str,
    separate_vocal_first: bool,
    sep_preset: str,
    backend_pref: str,
    model_name: str,
    device: str,
    language: str,
    lrc_format_label: str,
    song_title: str,
    song_artist: str,
    custom_prompt: str,
    beam_size: int,
    pause_gap_sec: float,
    max_line_units: float,
    no_speech_threshold: float,
    compression_ratio_threshold: float,
    log_prob_threshold: float,
    normalize_zh: bool,
    output_dir_text: str,
    repo_root: Path = REPO_ROOT,
) -> Tuple[str, str, str, Optional[str]]:
    """
    Gradio 点击回调：执行音频解码（可选先分离纯人声）+ AI 智能歌词识别，
    返回 (status_summary, lrc_text, plain_text, download_lrc_filepath)。
    """
    t_total = time.perf_counter()
    src_path, err = _resolve_input_audio_path(uploaded_file, local_audio_path)
    if err or src_path is None:
        return f"[参数错误] {err}", "", "", None

    inferred_title, inferred_artist = infer_title_artist_from_filename(src_path)
    final_title = (song_title or "").strip() or inferred_title
    final_artist = (song_artist or "").strip() or inferred_artist
    enhanced_lrc = (lrc_format_label != LRC_FORMAT_PLAIN)

    out_dir_str = (output_dir_text or "").strip() or "opt/lyrics"
    out_dir = Path(out_dir_str)
    if not out_dir.is_absolute():
        out_dir = (repo_root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = _BAD_FS_CHARS_RE.sub("_", src_path.stem).strip() or "lyrics"
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    out_lrc_path = out_dir / f"{safe_stem}_{ts_tag}.lrc"

    logs: List[str] = [f"输入文件：{src_path.name}"]
    work_dir = Path(tempfile.mkdtemp(prefix="vg_webui_lrc_"))
    try:
        sep_elapsed = 0.0
        intervals_obj: Optional[Dict[str, Any]] = None
        if separate_vocal_first:
            logs.append(f"步骤 1/2：正在使用 MDX-Net（预设={sep_preset}）提取纯干声...")
            try:
                asr_input_wav, dur_sec, intervals_obj, sep_elapsed = _separate_clean_vocal_for_asr(
                    src_path, work_dir, sep_preset, repo_root
                )
                iv_cnt = len((intervals_obj or {}).get("vocal_intervals") or [])
                logs.append(f"  ✓ 纯干声分离完成（耗时 {sep_elapsed}s，时长 {dur_sec:.1f}s，检测到 {iv_cnt} 个人声区间）")
            except Exception as sep_exc:
                logs.append(f"  ! 纯干声分离失败（{sep_exc}），自动降级为直接解码原曲进行识别...")
                asr_input_wav = work_dir / "direct_48k.wav"
                dur_sec = _decode_to_48k_wav(src_path, asr_input_wav, repo_root)
        else:
            asr_input_wav = work_dir / "direct_48k.wav"
            dur_sec = _decode_to_48k_wav(src_path, asr_input_wav, repo_root)
            logs.append(f"步骤 1/2：跳过分离，直接识别输入音频（时长 {dur_sec:.1f}s）")

        logs.append(
            f"步骤 2/2：启动 AI 歌词识别（backend={backend_pref}, model={model_name}, device={device}, lang={language}, beam={int(beam_size)}, enhanced={enhanced_lrc}）..."
        )
        res = generate_lrc_from_vocal(
            repo_root=repo_root,
            dry_vocal_path=asr_input_wav,
            out_lrc_path=out_lrc_path,
            song_title=final_title,
            song_artist=final_artist,
            custom_prompt=custom_prompt,
            intervals_obj=intervals_obj,
            duration_sec=dur_sec,
            model_name=model_name,
            backend_pref=backend_pref,
            language=language,
            beam_size=int(beam_size),
            enhanced_lrc=enhanced_lrc,
            pause_gap_sec=float(pause_gap_sec),
            max_line_units=float(max_line_units),
            no_speech_threshold=float(no_speech_threshold),
            compression_ratio_threshold=float(compression_ratio_threshold),
            log_prob_threshold=float(log_prob_threshold),
            normalize_zh=bool(normalize_zh),
            device=device,
        )

        if res.get("status") != "generated" or not out_lrc_path.is_file():
            reason = res.get("reason") or f"状态={res.get('status')}"
            logs.append(f"✗ 识别未产出有效歌词：{reason}")
            return "\n".join(logs), "", "", None

        lrc_text = out_lrc_path.read_text(encoding="utf-8")
        plain_text = strip_lrc_to_plain_text(lrc_text)
        total_sec = round(time.perf_counter() - t_total, 2)
        logs.append(
            f"✓ 识别成功！后端={res.get('backend')} ({res.get('device')}) | 语种={res.get('language')} | "
            f"行数={res.get('line_count')} | 格式={'增强逐字' if res.get('enhanced') else '标准行级'} | "
            f"ASR 耗时 {res.get('elapsed_sec')}s | 总耗时 {total_sec}s"
        )
        logs.append(f"保存路径：{out_lrc_path}")
        return "\n".join(logs), lrc_text, plain_text, str(out_lrc_path)
    except Exception as exc:
        logs.append(f"✗ 执行异常：{type(exc).__name__}: {exc}")
        return "\n".join(logs), "", "", None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_lrc_webui_tab(gr: Any, i18n: Any) -> None:
    """在 RVC WebUI 中挂载「AI 智能识别歌词」Tab（严格兼容 Gradio 3.14）。"""
    with gr.TabItem(i18n("AI智能识别歌词")):
        gr.Markdown(
            value=(
                "### AI 智能识别歌词（增强型逐字 LRC / 标准 LRC）\n"
                "指定任意 MP3 / WAV / FLAC / M4A 音频，自由调节分离策略、Whisper 模型与解码参数，"
                "实时生成带 `<mm:ss.xx>` 逐字时间戳的增强型 LRC 或标准行级 LRC，并支持一键下载。"
            )
        )

        with gr.Group():
            with gr.Row():
                asr_env_box = gr.Textbox(
                    label="算力机 ASR 环境与离线模型状态",
                    value=get_asr_env_summary(),
                    lines=3,
                    interactive=False,
                )
                refresh_env_btn = gr.Button("刷新环境状态")

            refresh_env_btn.click(
                fn=get_asr_env_summary,
                inputs=[],
                outputs=[asr_env_box],
                queue=False,
            )

        with gr.Row():
            with gr.Column():
                audio_upload = gr.File(
                    file_count="single",
                    label="方式 1：上传音频文件（MP3 / WAV / FLAC / M4A）",
                )
                local_path_input = gr.Textbox(
                    label="方式 2：直接填写算力机本地音频路径（优先于上方上传）",
                    placeholder=r"例如：D:\songs\云朵 - 化风行万里.mp3",
                    value="",
                )
                separate_first = gr.Checkbox(
                    label="先用 MDX-Net 自动分离纯人声再识别（输入带伴奏原曲 MP3 强烈建议勾选；已是干声可取消）",
                    value=True,
                    interactive=True,
                )
                sep_preset = gr.Dropdown(
                    label="人声分离预设（开启分离时生效）",
                    choices=["natural", "pure_voc_ft", "dry"],
                    value="natural",
                    interactive=True,
                )
                with gr.Row():
                    song_title_input = gr.Textbox(
                        label="歌名（可选，留空自动从文件名提取，作提示词与 [ti:]）",
                        placeholder="如：晴天",
                        value="",
                    )
                    song_artist_input = gr.Textbox(
                        label="歌手（可选，留空自动从文件名提取，作提示词与 [ar:]）",
                        placeholder="如：周杰伦",
                        value="",
                    )
                custom_prompt_input = gr.Textbox(
                    label="自定义补充 Prompt（可选：填入生僻词、人名或副歌关键词可明显提升准确率）",
                    placeholder="如：故事的小黄花，从出生那年就飘着",
                    value="",
                )

            with gr.Column():
                with gr.Row():
                    backend_dropdown = gr.Dropdown(
                        label="推理后端",
                        choices=["auto", "openai_whisper", "faster_whisper"],
                        value="auto",
                        interactive=True,
                    )
                    model_dropdown = gr.Dropdown(
                        label="Whisper 识别模型",
                        choices=list(SUPPORTED_ASR_MODELS),
                        value=DEFAULT_ASR_MODEL,
                        interactive=True,
                    )
                with gr.Row():
                    device_dropdown = gr.Dropdown(
                        label="运行设备",
                        choices=["auto", "cuda", "cpu"],
                        value="auto",
                        interactive=True,
                    )
                    lang_dropdown = gr.Dropdown(
                        label="识别语种",
                        choices=["auto", "zh", "yue", "en", "ja", "ko"],
                        value="auto",
                        interactive=True,
                    )
                lrc_format_radio = gr.Radio(
                    label="输出 LRC 格式",
                    choices=[LRC_FORMAT_ENHANCED, LRC_FORMAT_PLAIN],
                    value=LRC_FORMAT_ENHANCED,
                    interactive=True,
                )
                with gr.Row():
                    beam_slider = gr.Slider(
                        minimum=1,
                        maximum=8,
                        step=1,
                        value=5,
                        label="Beam Search 宽度（越大越准但稍慢，推荐 5）",
                        interactive=True,
                    )
                    pause_gap_slider = gr.Slider(
                        minimum=0.25,
                        maximum=1.50,
                        step=0.05,
                        value=0.55,
                        label="气口换句停顿阈值（秒，越小分行越碎）",
                        interactive=True,
                    )
                with gr.Row():
                    max_units_slider = gr.Slider(
                        minimum=8,
                        maximum=32,
                        step=1,
                        value=20,
                        label="单行最大视觉字宽（汉字计 1，英文计 0.55）",
                        interactive=True,
                    )
                    no_speech_slider = gr.Slider(
                        minimum=0.20,
                        maximum=0.95,
                        step=0.05,
                        value=0.60,
                        label="静音过滤阈值 no_speech_threshold",
                        interactive=True,
                    )
                with gr.Row():
                    comp_ratio_slider = gr.Slider(
                        minimum=1.4,
                        maximum=3.5,
                        step=0.1,
                        value=2.2,
                        label="防复读幻觉阈值 compression_ratio",
                        interactive=True,
                    )
                    log_prob_slider = gr.Slider(
                        minimum=-2.5,
                        maximum=0.0,
                        step=0.1,
                        value=-1.2,
                        label="低置信度阈值 log_prob_threshold",
                        interactive=True,
                    )
                with gr.Row():
                    normalize_zh_cb = gr.Checkbox(
                        label="自动将繁体转为简体中文（需安装 zhconv/opencc，保留粤语口语字）",
                        value=True,
                        interactive=True,
                    )
                    out_dir_input = gr.Textbox(
                        label="LRC 保存目录",
                        value="opt/lyrics",
                        interactive=True,
                    )

        start_btn = gr.Button("开始 AI 智能识别歌词", variant="primary")
        status_output = gr.Textbox(label="执行日志与耗时诊断", lines=5, interactive=False)

        with gr.Row():
            lrc_preview_output = gr.Textbox(
                label="生成的 LRC 歌词（可直接复制或校对）",
                lines=16,
                interactive=True,
            )
            plain_preview_output = gr.Textbox(
                label="纯文本歌词对照（已自动去除时间戳，便于快速核对字词）",
                lines=16,
                interactive=False,
            )

        lrc_download_file = gr.File(label="下载生成的 .lrc 歌词文件", interactive=False)

        start_btn.click(
            fn=run_webui_lrc_recognition,
            inputs=[
                audio_upload,
                local_path_input,
                separate_first,
                sep_preset,
                backend_dropdown,
                model_dropdown,
                device_dropdown,
                lang_dropdown,
                lrc_format_radio,
                song_title_input,
                song_artist_input,
                custom_prompt_input,
                beam_slider,
                pause_gap_slider,
                max_units_slider,
                no_speech_slider,
                comp_ratio_slider,
                log_prob_slider,
                normalize_zh_cb,
                out_dir_input,
            ],
            outputs=[
                status_output,
                lrc_preview_output,
                plain_preview_output,
                lrc_download_file,
            ],
            api_name="ai_lrc_recognize",
        )
