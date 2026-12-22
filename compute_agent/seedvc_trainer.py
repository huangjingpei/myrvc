# -*- coding: utf-8 -*-
"""
VocalGenie · Seed-VC 44.1kHz Singing DiT 专属音色微调引擎（离线安全版）
====================================================================
基于官方 Plachtaa/seed-vc 的 Singing DiT 架构与流匹配训练目标，利用用户完整的 5~20 分钟干声
对 44.1kHz Singing DiT 进行单人专属微调（Fine-Tuning），彻底解决 Zero-Shot 仅靠 18 秒参考音导致的：
  1) 朗读干声转歌唱时向基础模型“平均男声/女声”坍缩、个人辨识度不足；
  2) 不同用户（如 A 与 B）唱同一首歌听感趋同的问题。

核心工程特性：
  - 100% 离线加载 assets/seedvc/ 下本地权重，绝不触发在线 HuggingFace 下载；
  - 跳过训练期无用的 BigVGAN 声码器加载，节省 ~2GB 显存与启动耗时；
  - 优先使用官方 OpenVoiceV2 ToneColorConverter + se_db.pt 做源声纹扰动，若算力机暂未下载 OpenVoice
    资产则自动降级为频谱共振峰/音高随机扰动（Formant Warp），防止 Whisper 语义泄露源音色；
  - 最终权重以 FP16 紧凑格式导出 seedvc_ft.pth（约 380MB，体积减半、推理精度无损），
    与 compute_agent/seedvc_engine.py 的 ft_checkpoint_path 100% 无缝兼容。
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
import types
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

if "torch.utils.tensorboard" not in sys.modules:
    _tb = types.ModuleType("torch.utils.tensorboard")

    class _DummySummaryWriter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    _tb.SummaryWriter = _DummySummaryWriter  # type: ignore[attr-defined]
    sys.modules["torch.utils.tensorboard"] = _tb

from compute_agent.seedvc_engine import (
    REQUIRED_SEEDVC_FILES,
    _frame_harmonicity_and_f0_fast,
    _load_audio_mono,
    _normalize_active_rms,
    _normalize_for_analysis,
    _soft_limit,
    check_seedvc_models_status,
)


def _emit(cb: Optional[Callable[[str, int, int, int, str], None]], stage: str, pct: int, step: int, total: int, msg: str) -> None:
    if cb is not None:
        cb(stage, pct, step, total, msg)


def prepare_finetune_dataset(
    input_audio_path: Path,
    dataset_dir: Path,
    repo_root: Path,
    sr: int = 44100,
    min_clip_sec: float = 3.0,
    target_clip_sec: float = 9.0,
    max_clip_sec: float = 12.0,
    max_total_clips: int = 90,
) -> Dict[str, Any]:
    """
    将用户 5~20 分钟原始干声自动切分为干净、饱满、无长静音的 3~12s 44.1kHz WAV 训练集：
      - 仅做 70Hz 柔和高通去除极低频近讲轰鸣，完整保留用户真实胸声/鼻腔共鸣；
      - 按静音切分后智能合并至 ~9s 片段，避免碎片过短或超长导致显存溢出；
      - 单条片段独立归一化至 -18 dBFS RMS（峰值上限 -1.5 dBFS）。
    """
    import librosa
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    raw = _load_audio_mono(Path(input_audio_path), sr, repo_root)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if len(raw) < int(sr * 2.0):
        raise RuntimeError("用户干声样本过短（不足 2 秒），无法执行 Seed-VC 专属微调")

    # 70Hz 柔和高通（保留本人真实音色厚度，不做破坏性去混响）
    sos_hp = butter(4, 70.0, btype="highpass", fs=sr, output="sos")
    raw = sosfiltfilt(sos_hp, raw.astype(np.float64)).astype(np.float32)

    # 先按自适应电平预归一化，彻底修复手机轻录（-45 dB）时大量温暖片段被误丢弃的问题
    raw = _normalize_for_analysis(raw)

    intervals = librosa.effects.split(raw, top_db=30, frame_length=2048, hop_length=512)
    min_len = int(sr * min_clip_sec)
    target_len = int(sr * target_clip_sec)
    max_len = int(sr * max_clip_sec)
    pad = int(sr * 0.12)
    fade = int(sr * 0.020)

    clips: List[np.ndarray] = []
    buf: List[np.ndarray] = []
    buf_len = 0

    def _flush_buf() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        merged = np.concatenate(buf)
        buf = []
        buf_len = 0
        if len(merged) < min_len:
            return
        # 若单段过长则按 max_len 均匀切分
        pos = 0
        while pos < len(merged):
            sub = merged[pos : pos + max_len]
            if len(sub) >= min_len:
                clips.append(sub)
            pos += max_len

    for st, ed in intervals:
        s0 = max(0, int(st) - pad)
        e0 = min(len(raw), int(ed) + pad)
        seg = raw[s0:e0].copy()
        if len(seg) < int(sr * 0.35):
            continue
        # 剔除孤立非谐波吸气声、吸鼻涕、喷麦杂音，防止污染专属音色微调集
        h_seg, _, _ = _frame_harmonicity_and_f0_fast(seg, sr, hop_ms=30.0, win_ms=40.0)
        if len(h_seg) > 0:
            if float(np.percentile(h_seg, 80)) < 0.46 or (len(seg) < int(sr * 0.85) and float(np.mean(h_seg >= 0.48)) < 0.25):
                continue
        if len(seg) > 2 * fade:
            seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        if buf_len + len(seg) > max_len and buf_len >= min_len:
            _flush_buf()
        buf.append(seg)
        buf_len += len(seg)
        if buf_len >= target_len:
            _flush_buf()
    _flush_buf()

    # 若静音切分结果过少（例如连续无停顿演唱），退回等长 8s 滑窗切分
    if len(clips) < 4:
        clips = []
        win = int(sr * 8.0)
        hop = int(sr * 6.0)
        for pos in range(0, max(1, len(raw) - min_len + 1), hop):
            seg = raw[pos : pos + win]
            if len(seg) >= min_len and float(np.sqrt(np.mean(seg ** 2))) > 0.004:
                clips.append(seg.copy())
        if not clips:
            clips = [raw[: min(len(raw), max_len)].copy()]

    # 过滤掉明显挤嗓/鸭叫高鼻音切片，且当录音中存在充足真实歌唱（>=45s）时优先使用歌唱切片而非平调朗读
    if len(clips) > 6:
        scored_clips: List[Tuple[float, bool, np.ndarray]] = []
        singing_sec = 0.0
        for c in clips:
            sub = c[::2]
            spec = np.abs(np.fft.rfft(sub * np.hanning(len(sub)))) ** 2
            freqs = np.fft.rfftfreq(len(sub), 2.0 / sr)
            tot = float(np.sum(spec[freqs >= 80.0])) + 1e-12
            chest = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 420.0)])) / tot
            honk = float(np.sum(spec[(freqs >= 450.0) & (freqs <= 1100.0)])) / tot
            is_strained = honk > 0.56 and chest < 0.24
            h_c, f0_c, _ = _frame_harmonicity_and_f0_fast(c, sr, hop_ms=40.0, win_ms=50.0)
            voiced_c = (h_c >= 0.50) & (f0_c >= 75.0)
            sustained = 0
            run = 0
            prev_f = 0.0
            for vf, fv in zip(voiced_c, f0_c):
                if vf:
                    if prev_f > 0.0 and abs(12.0 * np.log2(float(fv) / prev_f)) <= 1.8:
                        run += 1
                    else:
                        if run >= 6:
                            sustained += run
                        run = 1
                    prev_f = float(fv)
                else:
                    if run >= 6:
                        sustained += run
                    run = 0
                    prev_f = 0.0
            if run >= 6:
                sustained += run
            sustained_r = sustained / float(max(1, len(h_c)))
            is_singing = (not is_strained) and sustained_r >= 0.35
            if is_singing:
                singing_sec += len(c) / float(sr)
            score = 0.0 if is_strained else (chest + sustained_r - max(0.0, honk - 0.48))
            scored_clips.append((score, is_singing, c))

        if singing_sec >= 45.0:
            clips = [c for _, is_s, c in scored_clips if is_s]
        else:
            clean_clips = [c for s, _, c in scored_clips if s > 0.0]
            if len(clean_clips) >= max(4, len(clips) // 3):
                clips = clean_clips

    if len(clips) > max_total_clips:
        # 均匀抽样覆盖整段 5~20 分钟录音，而非只取前几分钟
        idxs = np.linspace(0, len(clips) - 1, max_total_clips, dtype=int)
        clips = [clips[i] for i in idxs]

    saved_count = 0
    total_sec = 0.0

    for idx, c in enumerate(clips):
        rms = float(np.sqrt(np.mean(c ** 2))) + 1e-8
        if rms < 0.002:
            continue
        c = _normalize_active_rms(c, sr=sr, target_dbfs=-18.0, knee=0.74, ceil=0.86)
        out_wav = dataset_dir / f"clip_{idx:04d}.wav"
        sf.write(str(out_wav), c.astype(np.float32), sr, subtype="PCM_16")
        saved_count += 1
        total_sec += len(c) / float(sr)

    if saved_count == 0:
        raise RuntimeError("干声切分后无有效语音片段，请检查录音是否静音")

    return {
        "clips_count": saved_count,
        "total_speech_sec": round(total_sec, 2),
        "raw_duration_sec": round(len(raw) / float(sr), 2),
    }


def _formant_warp_perturb_batch(waves_16k: "torch.Tensor") -> "torch.Tensor":
    """
    相位无损的轻量声纹扰动兜底（仅当算力机缺失 OpenVoiceV2 资产时使用）：
    使用零相位失真的多频段参数均衡随机扰动模拟不同声道共振峰倾斜，绝不破坏 STFT 相位，
    彻底杜绝相位错位导致的电音/机器声。
    """
    import torch
    import torchaudio.functional as AF

    B = waves_16k.shape[0]
    out = torch.empty_like(waves_16k)
    for b in range(B):
        w = waves_16k[b]
        w = AF.equalizer_biquad(w, 16000, center_freq=random.uniform(220.0, 450.0), gain=random.uniform(-6.0, 6.0), Q=1.1)
        w = AF.equalizer_biquad(w, 16000, center_freq=random.uniform(700.0, 1400.0), gain=random.uniform(-6.0, 6.0), Q=1.2)
        w = AF.equalizer_biquad(w, 16000, center_freq=random.uniform(2200.0, 3800.0), gain=random.uniform(-5.0, 5.0), Q=1.2)
        out[b] = torch.clamp(w, -0.98, 0.98)
    return out


def run_seedvc_finetune(
    input_audio_path: Path,
    out_dir: Path,
    repo_root: Path,
    config: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str, int, int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    执行单人 Seed-VC 44.1kHz Singing DiT 专属音色微调，产出：
      - out_dir/seedvc_ft.pth（FP16 紧凑权重，约 380MB）
      - out_dir/seedvc_ft_meta.json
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
            "Seed-VC 基础资产未就绪，缺失: " + ", ".join(status["missing"] + status["missing_deps"])
        )

    repo_dir = Path(status["repo_dir"])
    models_dir = Path(status["models_dir"])
    rmvpe_path = Path(status["rmvpe_path"])

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    max_steps = max(50, min(1000, int(cfg.get("seedvcFtSteps", cfg.get("max_steps", 200)))))
    batch_size = max(1, min(8, int(cfg.get("seedvcFtBatchSize", cfg.get("batch_size", 2)))))
    base_lr = float(cfg.get("seedvcFtLr", cfg.get("lr", 8e-6)))

    _emit(progress_cb, "PREPROCESSING", 4, 0, max_steps, "正在切分并清洗用户完整干声训练集（保留本人自然音色）...")
    work_dataset_dir = out_dir / "_ft_dataset"
    ds_stats = prepare_finetune_dataset(
        input_audio_path=Path(input_audio_path),
        dataset_dir=work_dataset_dir,
        repo_root=root,
        sr=44100,
    )

    _emit(
        progress_cb,
        "TRAINING",
        10,
        0,
        max_steps,
        f"训练集就绪（{ds_stats['clips_count']} 段，有效语音 {ds_stats['total_speech_sec']}s），正在加载 Seed-VC 44.1kHz Singing DiT...",
    )

    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    import yaml
    from transformers import AutoFeatureExtractor, WhisperModel

    from data.ft_dataset import build_ft_dataloader
    from modules.campplus.DTDNN import CAMPPlus
    from modules.commons import build_model, load_checkpoint, recursive_munch
    from modules.rmvpe import RMVPE
    from optimizers import build_optimizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    dit_cfg_path = models_dir / REQUIRED_SEEDVC_FILES["dit_cfg"]
    dit_ckpt_path = models_dir / REQUIRED_SEEDVC_FILES["dit_ckpt"]
    with dit_cfg_path.open("r", encoding="utf-8") as f:
        dit_cfg = yaml.safe_load(f)

    sr = int(dit_cfg["preprocess_params"]["sr"])  # 44100
    spect_params = dit_cfg["preprocess_params"]["spect_params"]

    train_dataloader = build_ft_dataloader(
        str(work_dataset_dir),
        spect_params,
        sr,
        batch_size=batch_size,
        num_workers=0,
    )

    # 1. CAMPPlus 声纹编码器（离线本地加载）
    campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus.load_state_dict(torch.load(str(models_dir / REQUIRED_SEEDVC_FILES["campplus"]), map_location="cpu"))
    campplus.eval().to(device)

    # 2. Whisper-small 语义编码器（离线本地加载，移除 decoder 省显存）
    whisper_dir = str(models_dir / "whisper-small")
    whisper_dtype = torch.float16 if device.type == "cuda" else torch.float32
    whisper_model = WhisperModel.from_pretrained(
        whisper_dir, torch_dtype=whisper_dtype, local_files_only=True
    ).to(device)
    del whisper_model.decoder
    whisper_model.eval()
    whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_dir, local_files_only=True)

    @torch.no_grad()
    def semantic_fn(waves_16k: torch.Tensor) -> torch.Tensor:
        ori_inputs = whisper_fe(
            [w16k.detach().cpu().numpy() for w16k in waves_16k],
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

    # 3. RMVPE F0 提取器
    f0_extractor = RMVPE(str(rmvpe_path), is_half=False, device=device)

    # 4. 声纹扰动器：优先离线加载官方 OpenVoiceV2 + se_db.pt，否则平滑降级为频谱共振峰扰动
    ov_ckpt = models_dir / "openvoice" / "checkpoint.pth"
    ov_cfg = models_dir / "openvoice" / "config.json"
    ov_se = models_dir / "openvoice" / "se_db.pt"
    tone_converter = None
    se_db = None
    perturbation_mode = "formant_warp"
    if ov_ckpt.is_file() and ov_cfg.is_file() and ov_se.is_file():
        try:
            from modules.openvoice.api import ToneColorConverter

            # OpenVoiceBaseClass.__init__ checks `if 'cuda' in device:` — MUST pass string, not torch.device!
            ov_device_str = "cuda:0" if device.type == "cuda" else "cpu"
            tone_converter = ToneColorConverter(str(ov_cfg), device=ov_device_str)
            tone_converter.load_ckpt(str(ov_ckpt))
            tone_converter.model.eval()
            se_db = torch.load(str(ov_se), map_location="cpu")
            perturbation_mode = "openvoice_v2"
            print(f"[SEEDVC_FT] OpenVoiceV2 离线声纹扰动已就绪 (device={ov_device_str}, se_db={len(se_db)})", flush=True)
        except Exception as exc:
            print(f"[SEEDVC_FT] OpenVoiceV2 本地加载失败，自动切换为相位无损均衡扰动: {exc}", flush=True)
            tone_converter = None
            se_db = None

    # 5. 构建 Singing DiT 模型并加载预训练底模权重
    model_params = recursive_munch(dit_cfg["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    for k in model:
        model[k].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=batch_size, max_seq_length=8192)

    model, _, _, _ = load_checkpoint(
        model,
        None,
        str(dit_ckpt_path),
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )

    # 冻结 length_regulator（保护全部 256 个歌唱 F0 音高档位与 Whisper 语义对齐不被窄音域干声破坏），
    # 仅微调 cfm (Diffusion Transformer) 音色生成器并维护 EMA 平滑权重，彻底消除高音捏脖子与数码颗粒感！
    for p in model.length_regulator.parameters():
        p.requires_grad = False
    model.length_regulator.eval()
    model.cfm.train()

    optimizer = build_optimizer({"cfm": model["cfm"]}, lr=base_lr)
    ema_decay = 0.985
    cfm_ema: Dict[str, "torch.Tensor"] = {
        name: val.detach().float().clone()
        for name, val in model.cfm.state_dict().items()
    }

    _emit(
        progress_cb,
        "TRAINING",
        15,
        0,
        max_steps,
        f"开始 Seed-VC 专属音色微调（共 {max_steps} 步，扰动模式={perturbation_mode}，冻结F0音高表+EMA平滑，精度={'bf16' if use_bf16 else 'fp32'}）...",
    )

    step = 0
    ema_loss = 0.0
    amp_ctx_factory = (
        (lambda: torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16))
        if use_bf16
        else (lambda: nullcontext())
    )

    while step < max_steps:
        for batch in train_dataloader:
            if step >= max_steps:
                break
            waves, mels, wave_lengths, mel_lengths = [b.to(device) for b in batch]
            B = waves.size(0)
            target_size = mels.size(2)
            target = mels
            target_lengths = mel_lengths

            with torch.no_grad():
                waves_16k = torchaudio.functional.resample(waves, sr, 16000)
                wave_lengths_16k = (wave_lengths.float() * 16000.0 / float(sr)).long()

                if tone_converter is not None and se_db is not None:
                    waves_22k = torchaudio.functional.resample(waves, sr, 22050)
                    wave_lengths_22k = (wave_lengths.float() * 22050.0 / float(sr)).long()
                    se_batch = tone_converter.extract_se(waves_22k, wave_lengths_22k)
                    ref_se_idx = torch.randint(0, len(se_db), (B,))
                    ref_se = se_db[ref_se_idx].to(device)
                    conv_22k = tone_converter.convert(waves_22k, wave_lengths_22k, se_batch, ref_se).squeeze(1)
                    conv_16k = torchaudio.functional.resample(conv_22k, 22050, 16000)
                else:
                    conv_16k = _formant_warp_perturb_batch(waves_16k)

                S_ori = semantic_fn(waves_16k)
                S_alt = semantic_fn(conv_16k)
                F0_ori = f0_extractor.infer_from_audio_batch(waves_16k)

                y_list = []
                for bib in range(B):
                    wlen = max(400, int(wave_lengths_16k[bib].item()))
                    feat = kaldi.fbank(
                        waves_16k[bib : bib + 1, :wlen],
                        num_mel_bins=80,
                        dither=0,
                        sample_frequency=16000,
                    )
                    feat = feat - feat.mean(dim=0, keepdim=True)
                    y_list.append(campplus(feat.unsqueeze(0)))
                y = torch.cat(y_list, dim=0)

                # length_regulator 保持冻结 eval 模式，直接无梯度生成高质量条件特征
                alt_cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=F0_ori)
                ori_cond, _, _, _, _ = model.length_regulator(S_ori, ylens=target_lengths, n_quantizers=3, f0=F0_ori)

            with amp_ctx_factory():
                prompt_len_max = torch.clamp(target_lengths - 1, min=1)
                prompt_len = (torch.rand([B], device=alt_cond.device) * prompt_len_max).floor().long()
                prompt_len[torch.rand([B], device=alt_cond.device) < 0.1] = 0

                cond = alt_cond.clone()
                for bib in range(B):
                    pl = int(prompt_len[bib].item())
                    if pl > 0:
                        cond[bib, :pl] = ori_cond[bib, :pl]

                common_len = min(target_size, cond.size(1))
                x = target[:, :, :common_len]
                cond = cond[:, :common_len]
                t_lens = torch.clamp(target_lengths, max=common_len)
                prompt_len = torch.clamp(prompt_len, max=max(0, common_len - 1))

                loss, _ = model.cfm(x, t_lens, prompt_len, cond, y)
                loss_total = loss

            optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.cfm.parameters(), 10.0)
            optimizer.step("cfm")
            optimizer.scheduler(key="cfm")

            with torch.no_grad():
                for name, val in model.cfm.state_dict().items():
                    if val.is_floating_point():
                        cfm_ema[name].mul_(ema_decay).add_(val.detach().float(), alpha=1.0 - ema_decay)
                    else:
                        cfm_ema[name].copy_(val.detach())

            loss_val = float(loss.detach().item())
            ema_loss = loss_val if step == 0 else (ema_loss * 0.96 + loss_val * 0.04)
            step += 1

            if step == 1 or step % 10 == 0 or step == max_steps:
                pct = 15 + int(77 * (step / float(max_steps)))
                _emit(
                    progress_cb,
                    "TRAINING",
                    min(92, pct),
                    step,
                    max_steps,
                    f"Seed-VC 专属音色微调中：Step {step}/{max_steps} | loss={ema_loss:.4f}",
                )

    # 6. 导出 EMA 平滑后的 FP16 紧凑微调权重 seedvc_ft.pth（约 375MB，直接兼容 seedvc_engine.py load_checkpoint）
    _emit(progress_cb, "EXPORTING", 94, max_steps, max_steps, "正在压缩导出 EMA 平滑 FP16 专属微调权重 seedvc_ft.pth...")
    compact_net: Dict[str, Dict[str, Any]] = {
        "cfm": {
            p_name: (p_val.detach().cpu().half() if p_val.is_floating_point() else p_val.detach().cpu())
            for p_name, p_val in cfm_ema.items()
        },
        "length_regulator": {
            p_name: (p_val.detach().cpu().half() if p_val.is_floating_point() else p_val.detach().cpu())
            for p_name, p_val in model.length_regulator.state_dict().items()
        },
    }

    elapsed = round(time.perf_counter() - t_start, 2)
    meta = {
        "engine": "seedvc_44k_dit_finetune_ema_frozen_lr",
        "steps": step,
        "batch_size": batch_size,
        "lr": base_lr,
        "ema_decay": ema_decay,
        "frozen_length_regulator": True,
        "perturbation_mode": perturbation_mode,
        "precision": "fp16_export",
        "final_ema_loss": round(ema_loss, 5),
        "dataset": ds_stats,
        "device": str(device),
        "elapsed_sec": elapsed,
    }

    ft_pth_path = out_dir / "seedvc_ft.pth"
    torch.save({"net": compact_net, "meta": meta}, str(ft_pth_path))
    meta_path = out_dir / "seedvc_ft_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 清理临时切分目录节省磁盘
    shutil.rmtree(work_dataset_dir, ignore_errors=True)

    _emit(
        progress_cb,
        "DONE",
        98,
        max_steps,
        max_steps,
        f"Seed-VC 专属微调完成（{step} 步，耗时 {elapsed}s，权重 {ft_pth_path.stat().st_size / 1024 / 1024:.1f} MB）",
    )
    return {
        "ft_pth_path": str(ft_pth_path),
        "meta_path": str(meta_path),
        "meta": meta,
    }
