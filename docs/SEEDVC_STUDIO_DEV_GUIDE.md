# VocalGenie · myrvc Seed-VC 离线歌声合成引擎开发与音质 Double-Check 手册（Studio v2）

> **适用版本**：`myrvc` 分支 `myrvc`（commit `4e73949` 及以上）  
> **核心定位**：基于 `Plachtaa/seed-vc` 44.1kHz Singing DiT + NVIDIA BigVGAN v2 的离线云端歌声合成、母带精修与单人微调引擎，输出 48kHz 立体声 320kbps `baked_vocal.mp3`，严格对齐 VocalGenie `CLOUD_BAKED` 双轨播放架构。

---

## 1. 架构总览与核心文件

### 1.1 系统调用与数据流架构

```mermaid
flowchart TD
    A["VocalGenie SaaS 业务服务器"] -->|"HMAC + X-VG-Job-Spec + ZIP/URL"| B["compute_agent/app.py<br/>FastAPI 算力代理"]
    B -->|"合成车道 (max=1)"| C["compute_agent/seedvc_runner.py<br/>SeedVcJobRunner + 5s Watchdog"]
    B -->|"微调车道 (max=1)"| T["compute_agent/job_runner.py<br/>TrainingJobRunner"]
    C -->|"隔离独立子进程 (退出即 100% 释放显存)"| D["compute_agent/seedvc_cli.py"]
    D --> E["compute_agent/seedvc_engine.py<br/>run_seedvc_synthesis (Studio v2)"]
    T -->|"隔离独立子进程"| TC["compute_agent/seedvc_trainer_cli.py"]
    TC --> TE["compute_agent/seedvc_trainer.py<br/>run_seedvc_finetune"]
    E --> O1["out/clean_ref.wav<br/>(44.1kHz 参考声纹, 供复核)"]
    E --> O2["out/baked_vocal.mp3<br/>(48kHz 立体声 320kbps)"]
    E --> O3["out/meta.json<br/>(全链路可观测指标)"]
```

### 1.2 核心代码模块清单

| 模块路径 | 职责说明 |
| :--- | :--- |
| `compute_agent/app.py` | FastAPI 鉴权与 HTTP 路由入口（`/api/v1/health`、`/api/v1/synth/jobs`、产物下载、SHA-256 微调权重缓存） |
| `compute_agent/seedvc_runner.py` | 合成车道串行调度器：拉取/解压输入、`seedvcUseFinetuned` 开关分流、子进程启动、`[SYNTH_STAGE]` 进度解析、5 秒轮询 Watchdog 超时强杀 |
| `compute_agent/seedvc_cli.py` | 合成隔离进程 CLI 入口（确保每首歌跑完由操作系统 100% 回收 CUDA 显存与主机内存） |
| `compute_agent/seedvc_engine.py` | **Studio v2 合成与母带核心**：歌唱感知参考优选、混合去混响、FP32 Whisper 居中滑窗、RMVPE + F0 净化、BF16 DiT 静音分块零漂移拼接、48kHz 透明母带链与 MP3 编码 |
| `compute_agent/seedvc_trainer.py` | 单人专属微调引擎：歌唱优选切片、OpenVoiceV2 声纹扰动、冻结 `length_regulator`、BF16 + EMA 平滑、FP16 紧凑权重导出（~375MB） |
| `compute_agent/seedvc_trainer_cli.py` | 微调隔离进程 CLI 入口 |
| `compute_agent/roformer_separator.py` | BS-RoFormer 人声分离与 Mel-Band-RoFormer 温和去混响（`run_single_roformer_dereverb`） |
| `compute_agent/vgfeat_extractor.py` | `repair_raspy_vowel_f0_dropouts` 沙哑高音假掉零修复与 48Hz 高通滤波器系数 |
| `tests/test_seedvc_agent.py` | 8 项核心单测（API 安全校验、歌唱优选、去杂音、F0 净化、零漂移拼接、母带动态余量、微调切片） |

### 1.3 必需的离线模型资产目录

引擎全程强制 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`，绝不触发在线下载。默认目录 `assets/seedvc/`（可通过 `VG_SEEDVC_MODELS_DIR` 覆盖）：

| 资产键 | 相对路径（`assets/seedvc/` 下） | 用途 |
| :--- | :--- | :--- |
| `dit_ckpt` | `dit/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth` | 官方 44.1kHz Singing DiT 底模（820 MB） |
| `dit_cfg` | `dit/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml` | Singing DiT 架构与梅尔配置（128 mel, hop=512） |
| `bigvgan_ckpt` / `cfg` | `bigvgan/bigvgan_generator.pt` + `config.json` | NVIDIA BigVGAN v2 44.1kHz 128-band 声码器 |
| `whisper` | `whisper-small/model.safetensors` + `config.json` + `preprocessor_config.json` | Whisper-small 语音内容编码器（推理时丢弃 decoder） |
| `campplus` | `campplus/campplus_cn_common.bin` | FunASR CAM++ 192 维说话人声纹编码器 |
| `rmvpe` | `rmvpe/rmvpe.pt`（或复用 `assets/rmvpe/rmvpe.pt`） | RMVPE 100Hz 高精度基频提取器 |
| `openvoice`（微调可选） | `openvoice/checkpoint.pth` + `config.json` + `se_db.pt` | OpenVoiceV2 源声纹扰动（微调防音色泄露） |
| `pymss_weights`（去混响可选） | `assets/pymss_weights/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt` | Mel-Band-RoFormer 温和去混响权重（72% 混合） |

---

## 2. 完整调用方式与参数规范

### 2.1 方式 A：HTTP Compute Agent API（线上业务标准调用）

所有接口均需通过 `compute_agent/auth.py` 的 HMAC-SHA256 签名头认证：
- `X-VG-Key-Id`：密钥 ID
- `X-VG-Timestamp`：Unix 秒级时间戳
- `X-VG-Nonce`：随机防重放串
- `X-VG-Signature`：签名值（流式接口 payload 摘要固定为 `"STREAM"`，JSON 接口为 body SHA-256）

#### 1) 健康检查与缓存查询：`GET /api/v1/health`
返回核心字段：
- `seedvc_ready` (`bool`)：代码仓、全部模型文件及依赖是否就绪（使用 `importlib.util.find_spec`，零内存泄漏）
- `synth_status`：`"IDLE"` 或 `"BUSY"`
- `cached_ft_sha256s`：算力机 `assets/seedvc_ft_cache/` 中已缓存的微调权重 SHA-256 列表（命中时业务端无需重复上传 380MB 权重）

#### 2) 提交合成任务：`POST /api/v1/synth/jobs`
- 请求头：`X-VG-Job-Spec` = Base64 编码的 UTF-8 JSON：
```json
{
  "job_key": "synth_u4_m101_j169",
  "user_id": 4,
  "master_song_id": 101,
  "voice_model_id": 13,
  "allow_overlap": true,
  "dry_vocal_url": "https://.../dry_vocal.mp3",
  "ref_vocal_url": "https://.../user_sample.wav",
  "dry_filename": "dry_vocal.mp3",
  "ref_filename": "ref_vocal.wav",
  "ft_ckpt_url": "https://.../seedvc_ft.pth",
  "ft_ckpt_sha256": "64位小写sha256",
  "synthesis_config": {
    "seedvcDiffusionSteps": 45,
    "seedvcCfgRate": 0.65,
    "seedvcPitchShift": 0,
    "seedvcAutoCleanRef": true,
    "seedvcRefDereverb": true,
    "seedvcAutoF0Adjust": false,
    "seedvcStudioReverbWet": 0.0,
    "seedvcVocalBitrateKbps": 320,
    "seedvcUseFinetuned": false
  }
}
```
- 请求体（二选一或混合）：
  - **空体**：全部通过 `dry_vocal_url` / `ref_vocal_url` / `ft_ckpt_url` 流式直拉；
  - **ZIP 流**：包含扁平文件名 `dry_vocal.<ext>`、`ref_vocal.<ext>`、可选 `ft_ckpt.pth`（上传后自动按 SHA-256 落盘到 `assets/seedvc_ft_cache/`）。
- 状态码：`200` 已受理（返回 `remote_job_id`）、`409` 车道忙、`413` 包体超限、`499` 客户端断连（自动清理临时目录）、`507` 磁盘空间不足。

#### 3) 轮询进度、取消与拉取产物
- 查询状态：`GET /api/v1/synth/jobs/{remote_job_id}`  
  状态机：`ACCEPTED` → `DOWNLOADING` → `CLEANING_REF` → `SYNTHESIZING` → `MASTERING` → `READY_FOR_DOWNLOAD`（或 `FAILED` / `CANCELLED`）。
- 取消任务：`POST /api/v1/synth/jobs/{remote_job_id}/cancel`
- 下载产物：`GET /api/v1/synth/jobs/{remote_job_id}/artifacts/{filename}`  
  允许白名单：`baked_vocal.mp3`、`clean_ref.wav`、`meta.json`。

---

### 2.2 方式 B：独立命令行 CLI（推荐用于本地 / 算力机音质 Double-Check 与 A/B 对比）

无需启动业务服务器或 FastAPI，直接在算力机根目录执行单曲隔离推理：

```powershell
# 1) 纯官方底模 Zero-Shot（当前推荐生产基线 Studio v2）
.\.venv\Scripts\python.exe -u -m compute_agent.seedvc_cli `
  --dry-vocal "D:\test\dry_vocal.mp3" `
  --ref-vocal "D:\test\user_sample.wav" `
  --out-dir "D:\test\out_studio_v2" `
  --repo-root "D:\work\Retrieval-based-Voice-Conversion-WebUI" `
  --config-json "{\"seedvcDiffusionSteps\":45,\"seedvcCfgRate\":0.65,\"seedvcAutoCleanRef\":true,\"seedvcRefDereverb\":true,\"seedvcStudioReverbWet\":0.0,\"seedvcUseFinetuned\":false,\"seedvcVocalBitrateKbps\":320}"

# 2) 使用专属微调权重对比（传入 --ft-checkpoint）
.\.venv\Scripts\python.exe -u -m compute_agent.seedvc_cli `
  --dry-vocal "D:\test\dry_vocal.mp3" `
  --ref-vocal "D:\test\user_sample.wav" `
  --out-dir "D:\test\out_finetuned" `
  --ft-checkpoint "D:\test\seedvc_ft.pth" `
  --config-json "{\"seedvcDiffusionSteps\":45,\"seedvcCfgRate\":0.65,\"seedvcStudioReverbWet\":0.0}"
```

独立运行单人专属微调：
```powershell
.\.venv\Scripts\python.exe -u -m compute_agent.seedvc_trainer_cli `
  --input-audio "D:\test\user_5min.wav" `
  --out-dir "D:\test\ft_out" `
  --config-json "{\"seedvcFtSteps\":200,\"seedvcFtBatchSize\":2,\"seedvcFtLr\":0.000008}"
```

### 2.3 方式 C：Python API 直调（用于单阶段独立排查）

```python
from pathlib import Path
from compute_agent.seedvc_engine import (
    prepare_clean_user_reference,
    apply_studio_vocal_chain,
    run_seedvc_synthesis,
)

# 仅测试参考干声清洗效果（几秒出 clean_ref.wav，直接试听验收！）
ref_stats = prepare_clean_user_reference(
    ref_audio_path=Path("user_5min.wav"),
    out_wav_path=Path("out/clean_ref.wav"),
    repo_root=Path("."),
    auto_clean_ref=True,
    ref_dereverb=True,
    target_sec=16.0,
)
print(ref_stats)
```

### 2.4 核心配置参数字典与生产推荐基线

| 参数键 (`synthesis_config`) | 范围 | Studio v2 生产默认值 | 作用与音质影响 |
| :--- | :--- | :--- | :--- |
| `seedvcDiffusionSteps` | `15 ~ 60` | **`45`** | 流匹配扩散步数；具体增加步数是否改善某首歌需对照试听，不以步数代替声源与参考检查 |
| `seedvcCfgRate` | `0.0 ~ 1.0` | **`0.65`** | 无分类器引导强度。偏低会让音色像度与吐字轮廓变软；偏高容易发硬或金属化 |
| `seedvcAutoCleanRef` | `bool` | **`true`** | 开启歌唱感知选段 + 75Hz HPF + 谐波门控去吸气/吸鼻涕 + `-18 dBFS` 真 RMS 对齐 |
| `seedvcRefDereverb` | `bool` | **`true`** | 开启 Mel-Band-RoFormer **72% 湿 / 28% 干**混合去混响（去房间盒味同时保留胸声厚度） |
| `seedvcStudioReverbWet` | legacy 字段 | 云端固定干声 | 非零旧值会被忽略并写入 `quality_warnings`；原随机卷积尾音可能给辅音增加颗粒 |
| `seedvcUseFinetuned` | `bool` | **`false`** | 默认用官方 44.1kHz Singing DiT；只有确认该微调权重听感正常后才显式设为 `true` |
| `seedvcAutoF0Adjust` | `bool` | **`false`** | **唱歌务必保持 `false`**（开启会强行平移音高导致与伴奏跑调） |
| `seedvcPitchShift` | `-12 ~ +12` | **`0`** | 人工半音移调（跨性别翻唱才需 `±12`，平时保持 `0`） |
| `seedvcVocalBitrateKbps` | `192 ~ 320` | **`320`** | 输出 `baked_vocal.mp3` 恒定码率（48kHz 立体声） |

常用环境变量：
- `VG_SEEDVC_REPO_DIR` / `VG_SEEDVC_MODELS_DIR`：覆盖源码或模型目录
- `VG_AGENT_SYNTH_TIMEOUT_SEC`：子进程超时秒数（默认 `1800`，Watchdog 每 5s 巡检防静默挂死）
- `VG_AGENT_MAX_SYNTH_BUNDLE_MB`：ZIP 上传包上限（默认 `800` MB）

---

## 3. Studio v2 端到端音频处理流水线详解

每一首歌曲在 `run_seedvc_synthesis()` 内严格按以下 **6 个阶段**串行执行：

### Stage 1：歌唱感知参考声纹清洗（`select_best_reference_window_with_meta` + `prepare_clean_user_reference`）
1. **自适应预归一化（`_normalize_for_analysis`）**：按 99.5 分位对齐到 `0.50`（上限增益 `100x`），消除不同手机录音 `-48 dB ~ 0 dB` 的巨大电平差异。
2. **歌唱感知 24s 窗口优选**：
   - 使用向量化批量 FFT 自相关（`_frame_harmonicity_and_f0_fast`，5 分钟仅耗时 `0.46s`）计算每 40ms 帧的谐波周期度 `HNR` 与基频 `F0`；
   - 计算**持续稳音占比**（连续 `>=240ms` 且相邻帧跳变 `<=1.8` 半音的发声比例）——真实歌唱段通常在 `0.55~0.95`，平调朗读仅 `0.05~0.25`，彻底杜绝误选末尾朗读；
   - 联合奖励开放歌唱音域（`175~380 Hz`）、旋律跨度（`>3.5` 半音）、温润胸声（`120~420 Hz`）与清晰歌手共振峰（`2.2k~5k Hz`）；
   - 惩罚近讲过闷（`chest > 66%`）、**严惩挤嗓/鸭叫中频堆积（`450~1100 Hz > 44%`）**、重罚原始削波（`|raw| > 0.96`）与高脉冲峰均比（`crest > 15 dB`）。
3. **72% 混合去混响 + 零破坏性 EQ**：
   - 若开启 `seedvcRefDereverb`，运行 `less_aggressive` RoFormer 去混响并与原声按 `0.72 * derev + 0.28 * dry` 混合；
   - **仅做 75Hz 4 阶高通**，绝不在 `mel2` 上提前挖低频或拔刺耳高频。
4. **谐波门控去杂音 + 完整乐句收尾**：
   - `librosa.effects.split(top_db=28)` 切分后，逐段校验 `p80(HNR) >= 0.48` 与有效谐波占比，自动剔除吸气、吸鼻涕、喷麦、唇齿爆音；
   - 在 `14.0s ~ 18.5s`（目标 `16.0s`）区间内严格在完整乐句末尾收尾，绝不拦腰截断最后一个字。
5. **真有效 RMS 对齐（`_normalize_active_rms`）**：对有效发声帧精准对齐至 `-18.0 dBFS`，仅对孤立瞬态峰值做 `knee=0.72 / ceil=0.86` 透明软限幅，确保 `mel2` 始终落在 DiT 最佳信噪比分布区。

### Stage 2：编码器电平对齐 + FP32 Whisper-small 居中滑窗
- 从 `src_44k` 降采样得到 16kHz 工作副本后，先经 `_normalize_active_rms(..., target_dbfs=-18.0)` 统一对齐响度，**仅用于 Whisper 与 RMVPE 特征提取**（不改变原始 `src_48k` 的母带响度参考）。
- `WhisperModel` 以 **`torch.float32`** 加载并显式 `.eval()`，传入 `sampling_rate=16000`。
- 超过 30s 的整曲采用 **30s 窗 / 10s 重叠留中策略**：每窗仅截取内部最稳定的 `[5s..25s]`（20s 核心区），消除 Whisper 在 30s 窗口边界处的语义退化。

### Stage 3：RMVPE F0 提取 + 假掉零修复 + 外科级歌唱 F0 净化（`sanitize_singing_f0`）
1. 在 `-18 dBFS` 归一化后的 `src_16k_enc` 上运行 RMVPE（`thred=0.03`），避免 `-32 dB` 轻唱歌曲出现 11 半音假八度跳变。
2. 先执行 `repair_raspy_vowel_f0_dropouts` 修复沙哑高音假掉零。
3. 再执行 `sanitize_singing_f0` 两道外科级净化：
   - **Pass 1（尾音/起音假八度清除）**：针对极低能量气声尾音/起音（`rms < 12%` 歌唱中位能量）且突跳 `>=4.5` 半音的假高音尖叫（如《你知道我在等你吗》`25.00s`“由”字尾音飙升至 `364 Hz`），直接归零为自然无声气声；
   - **Pass 2（孤立毛刺修复）**：针对持续发声中孤立 1~3 帧偏离局部 9 帧中值 `>4.5` 半音的次谐波毛刺，做对数线性插值修复，**100% 保留真实颤音（0.5~1.8 半音）与滑音**。

### Stage 4：静音感知乐句分块 + 零漂移 Overlap-Discard + BF16 DiT + BigVGAN v2
- **静音感知分块（`_plan_silence_aware_chunks`）**：在每块 `[55%..95%]` 区间内搜索 5 帧平滑 RMS 最低的乐句间静音谷底作为切分点，**绝不在歌词字词中间硬切**。
- **严格零采样漂移拼接**：每块向左右各延伸约 `0.75s` 重叠上下文送入 DiT；`prev_tail` 取自上一段切分点 `s_ed` **之后**的右侧重叠区 `[s_ed : s_ed + xfade_len]`，与下一段起始 `[s_st : s_st + xfade_len]` 同帧对齐做 `93ms` 升余弦交叉淡化。总输出帧数与原曲 **0 采样误差**，保证双轨播放严丝合缝。
- **精度与声码器**：Ampere 及以上显卡（如 A100）自动启用 `torch.bfloat16` autocast 跑 DiT 45 步流匹配；BigVGAN v2 固定在 FP32 下还原 44.1kHz 波形。

### Stage 5：透明录音棚 48kHz 母带人声链（`apply_studio_vocal_chain`）
44.1kHz 经 `scipy.signal.resample_poly` 高精度升采样至 48kHz 后，执行 5 步透明润色：
1. **自适应相对前瞻静音门控**：门限按本曲 `src_dry` 有效中位响度相对计算（`-36.5 dB` 关 / `-23.1 dB` 开），配 `15ms` 前瞻与 `200ms` 平滑释放——既清零乐句间扩散底噪，又绝不切碎 `-32 dB` 轻唱老歌的辅音起音。
2. **中性 EQ**：`80Hz` 4 阶 HPF → `-0.8 dB@250Hz (Q=1.0)`；取消 `3.2kHz` presence 和 `10kHz` shelf 提升，避免模型高频伪影被宽带推高或被播放器再次处理。
3. **动态分频去齿音（`_dynamic_deesser`）**：零相位提取 `6.2~9.5kHz`，仅当齿音能量占比 `>24%` 且超门限时平滑衰减最多 `3.0 dB`，杜绝尖刺 `s/sh/ch`。
4. **轻度软拐点压缩（`_soft_compressor`）**：`-20 dB` 阈值、`1.6:1` 压缩比、`6 dB` Soft-Knee、`+0.5 dB` makeup，保留主副歌动态，减少发紧感。
5. **相对响度 1:1 对齐 + 封顶防削波 + Plate 混响**：
   - 使用相对 `act_mask`（`ref_rms >= 0.25 * p90`）将有效 RMS 1:1 对齐原唱干声，**严格匹配 `accomp.mp3` 伴奏比例**；
   - 同时设立 **`-13.5 dBFS` 有效响度保护封顶**、透明软限幅和 MP3 编码前 `-2 dBTP` 余量，降低编码后过载风险；
   - 默认不叠加随机卷积混响；需要空间感时在混音端添加可控混响。

### Stage 6：320kbps 立体声 MP3 导出与 `meta.json`
使用 `ffmpeg -ar 48000 -ac 2 -c:a libmp3lame -b:a 320k` 编码为 `baked_vocal.mp3`，再解码成 PCM 测量实际成品的 RMS、样本峰值、4x 过采样真峰值和削波样本比例，并写入 `meta.json`。

---

## 4. Studio v2 优化总览（对比旧版的核心改进）

| 优化维度 | 旧版问题 | Studio v2 解决方案 | 核心收益 |
| :--- | :--- | :--- | :--- |
| **参考段优选** | 盲目看中频占比 + 绝对阈值 `0.018`，把用户 4 选成末尾朗读+吸鼻涕，把用户 8（`-45dB`）选成挤嗓段 | 自适应预归一化 + 向量化 HNR/持续稳音歌唱识别 + 反挤嗓/反削波评分 | 自动锁定最自然饱满的真实歌唱段，音色还原度与高音稳定性跃升 |
| **参考杂音与电平** | 单次喷麦把 `clean_ref` 压到 `-26.41 dB`；末尾硬切截断尾字；去混响 100% 干涩 + 破坏性 EQ | 谐波门控剔除吸气/吸鼻涕 + 完整乐句收尾 + 72% 混合去混响 + 零 EQ + 真有效 RMS 对齐 `-18 dB` | `mel2` 满信噪比驱动，底噪与电音颗粒大幅下降 |
| **输入电平与 F0** | `-32 dB` 轻歌直接进 RMVPE 产生 11 半音跳变；句尾气声假八度飙到 `364 Hz` 导致“由”字发怪 | 编码器专用 `-18 dBFS` 工作副本 + `sanitize_singing_f0` 清除尾音假尖叫与 1~3 帧毛刺 | 消除句尾怪音与高音颤抖/破音，保留真实颤音 |
| **语义与分块** | FP16 Whisper + 30s 边缘帧；固定分块拦腰切进歌词（如 `23.55s`） | **FP32 Whisper 留中滑窗 `[5s..25s]`** + **BF16 DiT** + 静音边界分块 + **零漂移拼接** | 吐字连贯无断层，整曲 0 采样漂移 |
| **母带与端侧协同** | 云端与播放端重复提升 presence/air，叠加压缩会让声音发紧发刺 | 中性 EQ + 轻压缩 + 默认干声 + 编码前真峰值余量 | 云端 MP3 不预加高频亮度或人工混响尾音 |
| **专属微调车道** | 旧版 OpenVoiceV2 传 `torch.device` 静默崩溃回退破相扰动；微调破坏 256 档 F0 表 | 修复 `device="cuda:0"` + 冻结 `length_regulator` + EMA + 歌唱优选切片 | 后续启用个人微调不再出现电音/鸭叫/高音捏脖子 |
| **稳定性与内存** | 健康检查导入重型库致内存慢涨；Windows 驱动异常时子进程静默死锁 | `importlib.util.find_spec` 零导入检测 + 5s Watchdog 自动强杀 + 子进程退出回收 | 算力机 7×24 长期运行零内存泄漏、零卡死 |

---

## 5. MP3 音质问题 Double-Check 排查手册

当你听到某首 `baked_vocal.mp3` 音质不理想时，**请严格按以下 6 步自上而下排查**，5 分钟内可 100% 定位是“源干声问题 / 参考声纹问题 / F0 问题 / DiT 生成问题 / 母带问题 / Android 端侧二次处理问题”中的哪一环。

### 第 1 步：先查 `meta.json` 关键健康指标（10 秒）

打开任务产物目录 `synth_jobs/<job_key>/out/meta.json`（或数据库 `song_synthesis_job.result_meta_json`），核对下表：

| `meta.json` 字段 | 健康标准 | 异常信号与含义 |
| :--- | :--- | :--- |
| `engine` | `"seedvc_44k_dit_bigvgan_v2_studio"` | 若不是此值，说明算力机未拉取最新代码或未重启 |
| `model_mode` | `"zero_shot"`（推荐） | 若为 `"finetuned"`，先确认是否使用了旧版有 bug 的微调权重 |
| `dit_precision` / `whisper_precision` | `"bfloat16"` / `"float32"` | A100 上应为 `bfloat16` + `float32` |
| `ref_stats.active_rms_db` | **约 `-20 ~ -16 dBFS`** | 该值对有效发声帧测量；整体 `ref_stats.rms_db` 会随乐句静音比例变化 |
| `ref_stats.duration_sec` | **`13.5 ~ 18.5s`** | `< 6s` 说明用户原录音有效发声极少或严重静音 |
| `ref_stats.selection.mode` | `"singing"`（有唱段时） | 若用户有唱歌却显示 `"speech"`，检查 `sustained` 与 `honk_pct` |
| `ref_stats.selection.honk_pct` | **`< 48%`** | `> 55%` 说明用户全段录音普遍挤嗓/偏尖，需重新录干声 |
| `rms_db`（成品 MP3 解码后） | **`-26.0 ~ -13.5 dB`**（贴合原唱干声） | 若 `> -12.0 dB` 可能接近削波；若比原唱干声低 `>4 dB` 需查门控 |
| `mp3_true_peak_dbtp` / `mp3_clipped_sample_pct` | 建议真峰值低于 `-1.0 dBTP`，削波比例为 `0` | 若编码后真峰值越过 `0 dBTP` 或削波比例非零，检查母带余量 |
| `stage_metrics` | 有 `dry_input`、`clean_reference`、`dit_output_44k`、`master_48k`、`encoded_mp3` 五段数据 | 首次出现峰值/响度异常的阶段就是优先排查点 |
| `quality_warnings` | 空列表 | 非空时按提示检查削波、参考段选择或 MP3 编码后峰值 |
| `f0_summary` | 有稳定的 voiced ratio 和中位 F0 | voiced ratio 极低或分位跨度异常时回听对应干声与 F0 轨迹 |
| `f0_repair.tail_glitches_zeroed` | `0 ~ 80` 正常 | 数值极高说明原唱干声气声/混响/伴奏残留较重 |

### 第 2 步：直接试听 `clean_ref.wav`（最关键！）

下载或播放 `synth_jobs/<job_key>/out/clean_ref.wav`（14~18 秒），用耳朵核对 4 点：
1. **是不是本人的真实歌声**（而非平调朗读）？
2. **有没有吸鼻涕、剧烈喘气、环境回声、背景音乐、削波爆音**？
3. **音色本身是否圆润自然**（不挤嗓、不鸭叫、不发闷）？
4. **开头与结尾是否自然完整**（无半个字被生硬截断）？
> **铁律**：Seed-VC 是 In-Context Learning，`clean_ref.wav` 里有任何杂音、发闷、挤嗓或朗读腔，成品 `baked_vocal.mp3` 都会 100% 继承放大。

### 第 3 步：原唱 `dry_vocal.mp3` 对比盲听（排除上游源问题）

把出现问题的那 5~10 秒同时切出 `dry_vocal.mp3`（原唱干声）和 `baked_vocal.mp3`（成品）对比听：
- 如果**原唱干声本身**在那个字就有严重烟嗓撕裂、伴奏串音、和声叠唱、或 RoFormer 去混响吞字，则根因在上游曲库分离阶段（`master_song` 分离参数，例如是否误开了 `useKaraoke` 或原曲本身极度沙哑），需更换更干净的原唱版本或重做母带分离。
- 如果**原唱干声很清晰**，但 `baked_vocal.mp3` 在该字模糊/跑调/发怪，则进入第 4~5 步。

### 第 4 步：单曲量化体检脚本（一键检查响度、削波、频段能量、F0 跳变）

在算力机或本地 Python 环境运行以下诊断命令，同时输出 `dry_vocal.mp3`、`clean_ref.wav`、`baked_vocal.mp3` 的硬指标：

```powershell
python -c "
import librosa, numpy as np
for label, p in [
    ('dry_vocal', r'D:\test\dry_vocal.mp3'),
    ('clean_ref', r'D:\test\out\clean_ref.wav'),
    ('baked_mp3', r'D:\test\out\baked_vocal.mp3'),
]:
    y, sr = librosa.load(p, sr=48000, mono=True)
    rms = 20*np.log10(np.sqrt(np.mean(y**2))+1e-9)
    pk  = 20*np.log10(np.max(np.abs(y))+1e-9)
    clip = 100*np.mean(np.abs(y) > 0.98)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))**2
    fr = np.fft.rfftfreq(len(y), 1/sr)
    tot = np.sum(spec[fr>=80]) + 1e-12
    b_low  = 100*np.sum(spec[(fr>=100)&(fr<400)])/tot
    b_mid  = 100*np.sum(spec[(fr>=400)&(fr<1200)])/tot
    b_pres = 100*np.sum(spec[(fr>=1200)&(fr<2500)])/tot
    b_clar = 100*np.sum(spec[(fr>=2500)&(fr<5000)])/tot
    b_air  = 100*np.sum(spec[(fr>=5000)&(fr<12000)])/tot
    print(f'{label:10s} | rms={rms:6.2f}dB pk={pk:5.2f}dB clip={clip:.3f}% | 100-400:{b_low:4.1f}% 400-1.2k:{b_mid:4.1f}% 1.2-2.5k:{b_pres:4.1f}% 2.5-5k:{b_clar:4.1f}% 5-12k:{b_air:4.1f}%')
"
```

**健康频谱参考区间（流行人声 `baked_vocal.mp3`）**：
- `clip`：**严格 `0.000%`**（`pk <= -0.8 dB`）
- `100~400 Hz`（胸声暖度）：`15% ~ 45%`（`< 10%` 会发薄单薄；`> 60%` 会发闷轰头）
- `400~1.2k Hz`（中频主体）：`30% ~ 55%`（`> 65%` 易鼻音/鸭叫/电话音）
- `2.5k~5k Hz`（吐字清晰度）：`3% ~ 16%`（`< 1.5%` 会发糊吐字不清；`> 22%` 会刺耳尖锐）
- `5k~12k Hz`（空气感/齿音）：`0.8% ~ 5%`（`> 8%` 会有金属嘶嘶声）

### 第 5 步：对照“听感症状 → 精准定位与修复”速查表

| 听感症状 | 最可能根因 | Double-Check 方法与修复动作 |
| :--- | :--- | :--- |
| **声音发薄、发刺、发脆、有金属感** | 1) 算力机未更新仍跑老双层 EQ；2) `cfg_rate` 过高（`>=0.75`）；3) Android 端叠加了 `StudioVocalChain::Bright` 或 `Natural` | 检查 `meta.json` 的 `engine` 是否为 `studio`；将 `cfg_rate` 保持 `0.60~0.65`；在手机端调音页将润色链切为 **关闭（Off）** 做 A/B 盲听对比 |
| **声音发闷、发糊、像蒙了层布** | 1) `clean_ref.wav` 房间混响过重或近讲太闷；2) `seedvcRefDereverb=false` 未开去混响；3) `2.5k~5k` 占比 `< 1.5%` | 听 `clean_ref.wav`，确认 `seedvcRefDereverb=true`；检查用户原始录音是否离麦太近导致严重近讲效应 |
| **个别字吐字不清、怪音、粘连** | 1) 原唱干声本身重度烟嗓/伴奏残留/和声干扰；2) 句尾气声 F0 假跳变；3) 引导强度不合适 | 先对比 `dry_vocal.mp3`、`clean_ref.wav` 和 `dit_output_44k` 阶段指标，再检查 `meta.json` `f0_repair`；参数对照时固定其余链路并做同段 A/B |
| **副歌高音发颤、捏脖子、鸭叫** | 1) `clean_ref.wav` 选到了低音朗读段或挤嗓段；2) `seedvcUseFinetuned=true` 加载了旧版损坏微调权重 | 听 `clean_ref.wav` 确认 `mode="singing"` 且 `honk_pct < 48%`；确保 `seedvcUseFinetuned=false`（或用 Studio v2 `seedvc_trainer.py` 重新微调后再启用） |
| **音色不像用户本人** | 1) 用户原始 5 分钟录音本身没有唱歌段、全为极轻朗读；2) 歌曲音域与用户跨度过大（如男唱女高音未移调） | 听 `clean_ref.wav` 是否像本人；若跨性别翻唱需设 `seedvcPitchShift`（`±12`）；若用户录音优质可重训 Studio v2 专属微调权重后开启 `seedvcUseFinetuned=true` |
| **某首歌音量爆音失真或声音特别小** | 1) 成品 MP3 与伴奏轨混音后超 0 dBFS 触发手机端 `ProgramMixer` 软限幅；2) 原唱干声本身特别轻（`-30 dB`） | 检查 `baked_mp3` 的 `clip%` 与 `rms_db` 是否贴合 `dry_vocal`；确认手机端 `aiVocalVolume` 与 `accompVolume` 未同时拉超 `1.0` |

### 第 6 步：隔离验证 Web 端 vs Android 端差异

- **后台 Web 试听（直接播放 `baked_vocal.mp3`）**：听到的是 **100% 纯云端产物**。
- **Android 手机端播放（`CLOUD_BAKED` 双轨模式）**：[android_audio_engine.cpp](file:///E:/VocalGenie/src/platform/android/android_audio_engine.cpp#L695-L720) 会在云端 `baked_vocal.mp3` 之后额外经过：
  1. `vocalGateGain(cursor, track->intervals)`（按 `intervals.json` 静音门控）
  2. `StudioVocalChain`（默认 `Natural`：90Hz HPF / -1.5dB@280Hz / -1.2dB@3.2kHz / +1.2dB@10kHz / 去齿音 / LA-2A 压限 / 轻微饱和）
  3. `StudioVocalReverb`（默认关闭，用户打开调音页混响时生效）
  4. `ProgramMixer`（与 `accomp.mp3` 叠加 + 软限幅）
- **Double-Check 黄金原则**：如果 **后台直接听 `baked_vocal.mp3` 清晰圆润**，但 **手机端听发薄/发闷/有顿挫**，则问题 100% 在手机端 `intervals.json` 门控、默认 `StudioVocalChain` 叠加或伴奏音量配比，而非 Seed-VC 合成引擎本身。
