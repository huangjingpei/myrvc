# -*- coding: utf-8 -*-
"""Single-GPU exclusive RVC v2 training + FP32 ONNX export job runner for myrvc."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from compute_agent.cache_cleaner import validate_managed_exp_name
from compute_agent.process_guard import assign_child_to_kill_on_close
from compute_agent.webui_manager import terminate_process_tree

SR_MAP = {"32k": 32000, "40k": 40000, "48k": 48000}
# 同时兼容英文与 zh_CN 日志（"Train Epoch: 5"、"====> 轮次：25"、"训练轮次：25 [100%]"）
EPOCH_RE = re.compile(r"(?:Train\s+Epoch|Epoch|训练轮次|轮次)\s*[:：=]?\s*(\d+)", re.IGNORECASE)
SEEDVC_FT_STAGE_RE = re.compile(r"^\[SEEDVC_FT_STAGE\]\s+([A-Z_]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.*)$")


def _env_timeout(name: str, default_sec: int, min_sec: int = 60) -> int:
    try:
        return max(min_sec, int(os.environ.get(name, str(default_sec))))
    except (TypeError, ValueError):
        return default_sec


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_info() -> List[Dict[str, Any]]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        gpus: List[Dict[str, Any]] = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "memory_total_mb": int(float(parts[2])),
                        "memory_used_mb": int(float(parts[3])),
                        "utilization_pct": int(float(parts[4])),
                    }
                )
        return gpus
    except Exception:
        return []


def _tail_text(path: Path, max_chars: int = 8000, max_bytes: int = 32768) -> str:
    """O(1) 内存读取日志文件末尾，避免训练期间 train.log 涨到数十 MB 时反复整文件读入内存。"""
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size > max_bytes:
                f.seek(size - max_bytes, os.SEEK_SET)
            else:
                f.seek(0, os.SEEK_SET)
            raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""


MAX_CACHED_JOBS = 100


class TrainingJobRunner:
    """
    Executes one RVC v2 training + FP32 ONNX export job at a time (single-GPU mutex).
    Invokes myrvc's native train/ scripts directly so it works even when WebUI is disabled.
    """

    def __init__(self, repo_root: Path, python_exe: str) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.python_exe = python_exe
        self.jobs_dir = self.repo_root / "compute_agent_jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir = self.repo_root / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._active_exp_name: Optional[str] = None
        self._active_procs: List[subprocess.Popen] = []
        self._cancel_requested = False
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._load_existing_jobs()

    def _job_file(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _load_existing_jobs(self) -> None:
        files = sorted(self.jobs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for idx, p in enumerate(files):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                jid = data.get("remote_job_id")
                if not jid:
                    continue
                if data.get("status") in ("ACCEPTED", "PREPROCESSING", "EXTRACTING", "TRAINING", "EXPORTING_ONNX"):
                    data["status"] = "FAILED"
                    data["error_stage"] = data.get("status")
                    data["error_message"] = "算力机代理进程重启，原训练子进程已中断"
                    self._save_job_unlocked(data)
                if idx < MAX_CACHED_JOBS:
                    self._jobs[jid] = data
            except Exception:
                pass

    def _evict_old_jobs_unlocked(self) -> None:
        if len(self._jobs) <= MAX_CACHED_JOBS:
            return
        candidates = [
            (jid, int(j.get("updated_at", 0)))
            for jid, j in self._jobs.items()
            if jid != self._active_job_id
            and j.get("status") in ("READY_FOR_DOWNLOAD", "FAILED", "CANCELLED")
        ]
        candidates.sort(key=lambda kv: kv[1])
        overflow = len(self._jobs) - MAX_CACHED_JOBS
        for jid, _ in candidates[:overflow]:
            self._jobs.pop(jid, None)

    def _save_job_unlocked(self, job: Dict[str, Any]) -> None:
        job["updated_at"] = int(time.time())
        if isinstance(job.get("log_tail"), str) and len(job["log_tail"]) > 8000:
            job["log_tail"] = job["log_tail"][-8000:]
        tmp = self._job_file(job["remote_job_id"]).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._job_file(job["remote_job_id"]))
        self._evict_old_jobs_unlocked()

    def active_exp_names(self) -> Set[str]:
        with self._lock:
            return {self._active_exp_name} if self._active_exp_name else set()

    def active_job_id(self) -> Optional[str]:
        with self._lock:
            return self._active_job_id

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_job_id is not None

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if not re.match(r"^[a-fA-F0-9_-]{8,64}$", str(job_id or "")):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return copy.deepcopy(job)
        # 被 LRU 淘汰的历史任务按需从磁盘读取，不常驻内存
        jfile = self._job_file(job_id)
        if jfile.is_file():
            try:
                return json.loads(jfile.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def get_artifact_path(self, job_id: str, filename: str) -> Optional[Path]:
        if filename not in ("generator.onnx", "manifest.json", "seedvc_ft.pth", "seedvc_ft_meta.json"):
            return None
        job = self.get_job(job_id)
        if not job:
            return None
        exp_name = job.get("exp_name")
        if not exp_name:
            return None
        target = (self.exports_dir / exp_name / filename).resolve()
        if not target.is_file():
            return None
        try:
            target.relative_to(self.exports_dir.resolve())
        except ValueError:
            return None
        return target

    def submit_job(
        self,
        exp_name: str,
        voice_model_id: int,
        user_id: int,
        sample_audio_path: Path,
        train_config: Dict[str, Any],
        onnx_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        exp = validate_managed_exp_name(exp_name)
        with self._lock:
            if self._active_job_id is not None:
                raise RuntimeError(f"BUSY:{self._active_job_id}")
            remote_job_id = uuid.uuid4().hex[:16]
            total_epoch = int(train_config.get("totalEpoch", train_config.get("total_epoch", 200)))
            job: Dict[str, Any] = {
                "remote_job_id": remote_job_id,
                "exp_name": exp,
                "voice_model_id": int(voice_model_id),
                "user_id": int(user_id),
                "status": "ACCEPTED",
                "stage_message": "任务已受理，准备预处理干声",
                "progress_pct": 2,
                "current_epoch": 0,
                "total_epoch": total_epoch,
                "train_config": train_config,
                "onnx_config": onnx_config,
                "artifacts": {},
                "log_tail": "",
                "error_stage": None,
                "error_message": None,
                "created_at": int(time.time()),
                "updated_at": int(time.time()),
                "finished_at": None,
            }
            self._jobs[remote_job_id] = job
            self._active_job_id = remote_job_id
            self._active_exp_name = exp
            self._active_procs = []
            self._cancel_requested = False
            self._save_job_unlocked(job)

        t = threading.Thread(
            target=self._run_job_thread,
            args=(remote_job_id, sample_audio_path),
            daemon=True,
        )
        t.start()
        return copy.deepcopy(job)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown remote_job_id: {job_id}")
            if self._active_job_id == job_id:
                self._cancel_requested = True
                procs = list(self._active_procs)
                job["stage_message"] = "正在停止训练子进程..."
                self._save_job_unlocked(job)
            else:
                return copy.deepcopy(job)

        for p in procs:
            terminate_process_tree(p)
        return self.get_job(job_id) or {}

    def shutdown(self) -> None:
        """Agent 退出时强制清理仍在运行的训练/导出子进程树与日志文件句柄，避免僵尸 GPU 进程泄露。"""
        with self._lock:
            self._cancel_requested = True
            procs = list(self._active_procs)
            active_id = self._active_job_id
            if active_id and active_id in self._jobs:
                job = self._jobs[active_id]
                prev_status = job.get("status")
                if prev_status in ("ACCEPTED", "PREPROCESSING", "EXTRACTING", "TRAINING", "EXPORTING_ONNX"):
                    job["status"] = "FAILED"
                    job["stage_message"] = "算力机代理正在停止，任务已终止"
                    job["error_stage"] = prev_status
                    job["error_message"] = "算力机代理正常退出，已清理训练子进程"
                    job["finished_at"] = int(time.time())
                    try:
                        self._save_job_unlocked(job)
                    except Exception:
                        pass
            self._active_procs = []
        for p in procs:
            terminate_process_tree(p)
            fh = getattr(p, "_vg_log_handle", None)
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

    def _safe_pretrained_path(self, rel_or_abs: str) -> str:
        raw = str(rel_or_abs or "").strip()
        if not raw:
            return ""
        cand = (self.repo_root / raw).resolve() if not os.path.isabs(raw) else Path(raw).resolve()
        try:
            cand.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError(f"预训练底模路径越界（拒绝访问仓库外文件）: {raw!r}") from exc
        if not cand.is_file():
            raise FileNotFoundError(f"预训练底模文件不存在: {raw}")
        return cand.relative_to(self.repo_root).as_posix()

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(fields)
            self._save_job_unlocked(job)

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def _spawn(
        self,
        args: List[str],
        env: Optional[Dict[str, str]] = None,
        console_log: Optional[Path] = None,
    ) -> subprocess.Popen:
        proc_env = os.environ.copy()
        proc_env["PYTHONIOENCODING"] = "utf-8"
        # 离线批处理（F0/HuBERT 特征提取、训练、ONNX 导出）关闭 CUDA Graph，
        # 避免变长切片反复捕获图引发显存膨胀及 Windows TCC/CUDA 11.8 驱动死锁。
        proc_env.setdefault("RVC_CUDA_GRAPH", "0")
        # 保留无声帧 f0==0.0（对齐官方 RVC v2 与歌灵端侧）并保存真 FP32 权重避免 FP16 提前截断损失人声细节
        proc_env.setdefault("RVC_INTERPOLATE_UNVOICED", "0")
        proc_env.setdefault("RVC_SAVE_FP32_WEIGHTS", "1")
        if env:
            proc_env.update(env)
        stdout_target = open(console_log, "ab") if console_log else subprocess.DEVNULL
        kwargs: Dict[str, Any] = {
            "cwd": str(self.repo_root),
            "env": proc_env,
            "stdout": stdout_target,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(args, **kwargs)
            assign_child_to_kill_on_close(proc)
        except Exception:
            if console_log and stdout_target is not subprocess.DEVNULL:
                try:
                    stdout_target.close()  # type: ignore[union-attr]
                except Exception:
                    pass
            raise
        proc._vg_log_handle = stdout_target if console_log else None  # type: ignore[attr-defined]
        with self._lock:
            self._active_procs.append(proc)
        return proc

    def _wait_procs(
        self,
        job_id: str,
        procs: List[subprocess.Popen],
        log_path: Optional[Path],
        stage_name: str,
        parse_epoch: bool = False,
        total_epoch: int = 200,
        fallback_log: Optional[Path] = None,
        timeout_sec: Optional[int] = None,
    ) -> None:
        started_at = time.monotonic()
        last_flush_at = started_at
        last_tail = ""
        last_epoch = -1
        try:
            while True:
                if self._is_cancelled():
                    for p in procs:
                        terminate_process_tree(p)
                    raise InterruptedError("任务已被管理员取消")
                if timeout_sec is not None and (time.monotonic() - started_at) > timeout_sec:
                    for p in procs:
                        terminate_process_tree(p)
                    raise TimeoutError(
                        f"{stage_name} 超过安全时限 ({timeout_sec}s)，已强制终止子进程以防 GPU 死锁"
                    )
                alive = [p for p in procs if p.poll() is None]
                failed_early = [p for p in procs if p.returncode not in (None, 0)]
                if failed_early and alive:
                    # 并行子进程中任一失败时立即终止同组其他进程，避免浪费显存与死等
                    for p in alive:
                        terminate_process_tree(p)
                    alive = []
                tail = _tail_text(log_path, 6000) if (log_path and log_path.is_file()) else ""
                if not tail and fallback_log and fallback_log.is_file():
                    tail = _tail_text(fallback_log, 6000)
                now_mono = time.monotonic()
                if tail and (tail != last_tail or (now_mono - last_flush_at) >= 15.0 or not alive):
                    updates: Dict[str, Any] = {"log_tail": tail}
                    if parse_epoch and total_epoch > 0:
                        matches = EPOCH_RE.findall(tail)
                        if matches:
                            ep = min(int(matches[-1]), total_epoch)
                            if ep >= last_epoch:
                                last_epoch = ep
                                pct = 20 + int((ep / max(total_epoch, 1)) * 65)
                                updates["current_epoch"] = ep
                                updates["progress_pct"] = min(85, max(20, pct))
                                updates["stage_message"] = f"模型训练中（Epoch {ep}/{total_epoch}）"
                    self._update_job(job_id, **updates)
                    last_tail = tail
                    last_flush_at = now_mono
                if not alive:
                    break
                time.sleep(2.0)

            for p in procs:
                rc = p.returncode
                if rc != 0:
                    tail = _tail_text(log_path, 4000) if log_path else ""
                    if fallback_log and fallback_log.is_file():
                        fb = _tail_text(fallback_log, 2000)
                        if fb:
                            tail = (tail + "\n[stderr/console]\n" + fb)[-4000:]
                    if tail:
                        self._update_job(job_id, log_tail=tail)
                    raise RuntimeError(f"{stage_name} 进程异常退出 (exit={rc}): {tail[-800:]}")
        finally:
            for p in procs:
                if p.poll() is None:
                    terminate_process_tree(p)
                fh = getattr(p, "_vg_log_handle", None)
                if fh is not None:
                    try:
                        fh.close()
                    except Exception:
                        pass
            with self._lock:
                for p in procs:
                    if p in self._active_procs:
                        self._active_procs.remove(p)

    def _prepare_filelist_and_config(
        self,
        exp_name: str,
        sr: str,
        if_f0: bool,
        version: str,
        speaker_id: int,
    ) -> None:
        exp_dir = self.repo_root / "logs" / exp_name
        gt_wavs_dir = exp_dir / "0_gt_wavs"
        feature_dir = exp_dir / ("3_feature256" if version == "v1" else "3_feature768")
        if not gt_wavs_dir.is_dir() or not feature_dir.is_dir():
            raise RuntimeError("预处理或特征提取输出目录缺失，无法生成 filelist.txt")

        names = {p.stem for p in gt_wavs_dir.iterdir() if p.is_file()} & {
            p.stem for p in feature_dir.iterdir() if p.is_file()
        }
        f0_dir = exp_dir / "2a_f0"
        f0nsf_dir = exp_dir / "2b-f0nsf"
        if if_f0:
            if not f0_dir.is_dir() or not f0nsf_dir.is_dir():
                raise RuntimeError("F0 特征目录缺失")
            names &= {p.name.split(".")[0] for p in f0_dir.iterdir() if p.is_file()}
            names &= {p.name.split(".")[0] for p in f0nsf_dir.iterdir() if p.is_file()}

        if not names:
            raise RuntimeError("没有可用于训练的有效音频切片，请检查干声是否静音或过短")

        def _esc(p: Path) -> str:
            return p.as_posix()

        opt: List[str] = []
        for name in sorted(names):
            if if_f0:
                opt.append(
                    f"{_esc(gt_wavs_dir)}/{name}.wav|{_esc(feature_dir)}/{name}.npy|"
                    f"{_esc(f0_dir)}/{name}.wav.npy|{_esc(f0nsf_dir)}/{name}.wav.npy|{speaker_id}"
                )
            else:
                opt.append(f"{_esc(gt_wavs_dir)}/{name}.wav|{_esc(feature_dir)}/{name}.npy|{speaker_id}")

        fea_dim = 256 if version == "v1" else 768
        now_s = self.repo_root.as_posix()
        mute_wav = self.repo_root / "logs" / "mute" / "0_gt_wavs" / f"mute{sr}.wav"
        if mute_wav.is_file():
            for _ in range(2):
                if if_f0:
                    opt.append(
                        f"{now_s}/logs/mute/0_gt_wavs/mute{sr}.wav|{now_s}/logs/mute/3_feature{fea_dim}/mute.npy|"
                        f"{now_s}/logs/mute/2a_f0/mute.wav.npy|{now_s}/logs/mute/2b-f0nsf/mute.wav.npy|{speaker_id}"
                    )
                else:
                    opt.append(
                        f"{now_s}/logs/mute/0_gt_wavs/mute{sr}.wav|{now_s}/logs/mute/3_feature{fea_dim}/mute.npy|{speaker_id}"
                    )

        random.shuffle(opt)
        (exp_dir / "filelist.txt").write_text("\n".join(opt), encoding="utf-8")

        cfg_rel = f"v1/{sr}.json" if (version == "v1" or sr == "40k") else f"v2/{sr}.json"
        cfg_src = self.repo_root / "configs" / cfg_rel
        if not cfg_src.is_file():
            raise FileNotFoundError(f"缺少 RVC 训练配置文件: {cfg_src}")
        cfg_data = json.loads(cfg_src.read_text(encoding="utf-8"))
        cfg_data.pop("speaker_info", None)
        (exp_dir / "config.json").write_text(
            json.dumps(cfg_data, ensure_ascii=False, indent=4, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _preflight_check_onnx_deps(self) -> None:
        """训练开始前快速校验 ONNX 导出依赖，避免跑完全部 Epoch 后在 Stage 4 才因缺包失败。"""
        probe_code = (
            "import onnx, onnxruntime; "
            "print(getattr(onnx, '__version__', '?'), getattr(onnxruntime, '__version__', '?'))"
        )
        proc = subprocess.run(
            [self.python_exe, "-c", probe_code],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            last_line = detail[-1] if detail else f"exit={proc.returncode}"
            raise RuntimeError(
                "算力机 Python 环境缺少或无法加载 ONNX 导出依赖（onnx / onnxruntime），已提前终止以避免白跑训练。"
                f"请在算力机执行：\"{self.python_exe}\" -m pip install \"onnx==1.17.0\" \"numpy>=1.26.4,<2\" "
                f"（原始错误：{last_line}）"
            )

    def _run_seedvc_finetune(
        self,
        job_id: str,
        exp_name: str,
        sample_audio_path: Path,
        export_dir: Path,
        tc: Dict[str, Any],
        pct_lo: int,
        pct_hi: int,
        timeout_sec: int,
    ) -> Dict[str, Any]:
        """在独立子进程中执行 Seed-VC 44.1kHz Singing DiT 专属音色微调，产出 seedvc_ft.pth。"""
        export_dir.mkdir(parents=True, exist_ok=True)
        ft_log = export_dir / "seedvc_ft.log"
        ft_log.write_text("", encoding="utf-8")

        ft_cfg = {
            "seedvcFtSteps": _clamp_int(tc.get("seedvcFtSteps", tc.get("seedvc_ft_steps", 250)), 250, 50, 1000),
            "seedvcFtBatchSize": _clamp_int(tc.get("seedvcFtBatchSize", tc.get("seedvc_ft_batch_size", 2)), 2, 1, 8),
            "seedvcFtLr": float(tc.get("seedvcFtLr", tc.get("seedvc_ft_lr", 1e-5))),
        }
        cmd = [
            self.python_exe,
            "-u",
            "-m",
            "compute_agent.seedvc_trainer_cli",
            "--input-audio", str(sample_audio_path),
            "--out-dir", str(export_dir),
            "--repo-root", str(self.repo_root),
            "--config-json", json.dumps(ft_cfg, ensure_ascii=False),
        ]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        t0 = time.monotonic()
        with ft_log.open("wb") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            assign_child_to_kill_on_close(proc)
            with self._lock:
                self._active_procs = [proc]
            assert proc.stdout is not None
            timed_out = threading.Event()
            stop_watch = threading.Event()

            def _ft_watchdog() -> None:
                while not stop_watch.wait(5.0):
                    if proc.poll() is not None:
                        return
                    if time.monotonic() - t0 > timeout_sec:
                        timed_out.set()
                        terminate_process_tree(proc)
                        return

            wd = threading.Thread(target=_ft_watchdog, daemon=True)
            wd.start()
            try:
                for raw_line in iter(proc.stdout.readline, b""):
                    log_f.write(raw_line)
                    log_f.flush()
                    if timed_out.is_set() or time.monotonic() - t0 > timeout_sec:
                        timed_out.set()
                        terminate_process_tree(proc)
                        raise TimeoutError(f"Seed-VC 专属微调超时 ({timeout_sec}s)")
                    if self._is_cancelled():
                        terminate_process_tree(proc)
                        raise InterruptedError("任务已被管理员取消")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    m = SEEDVC_FT_STAGE_RE.match(line)
                    if m:
                        raw_pct = max(0, min(100, int(m.group(2))))
                        cur_step = int(m.group(3))
                        tot_step = int(m.group(4))
                        msg = m.group(5).strip()
                        mapped_pct = pct_lo + int((pct_hi - pct_lo) * (raw_pct / 100.0))
                        self._update_job(
                            job_id,
                            status="TRAINING",
                            progress_pct=min(pct_hi, mapped_pct),
                            current_epoch=cur_step,
                            total_epoch=tot_step,
                            stage_message=msg,
                            log_tail=_tail_text(ft_log, 4000),
                        )
                if timed_out.is_set():
                    raise TimeoutError(f"Seed-VC 专属微调子进程静默卡死超时 ({timeout_sec}s)，已自动强杀释放算力")
            finally:
                stop_watch.set()
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            rc = proc.wait()

        with self._lock:
            self._active_procs = []

        if self._is_cancelled():
            raise InterruptedError("任务已被管理员取消")
        if rc != 0:
            tail = _tail_text(ft_log, 2000)
            raise RuntimeError(f"Seed-VC 专属微调子进程退出码 {rc}: {tail[-400:]}")

        ft_pth = export_dir / "seedvc_ft.pth"
        ft_meta = export_dir / "seedvc_ft_meta.json"
        if not ft_pth.is_file() or ft_pth.stat().st_size < 1024:
            raise FileNotFoundError("Seed-VC 专属微调完成但缺少 seedvc_ft.pth")

        ft_sha = sha256_file(ft_pth)
        # 同步缓存至算力机本地按 SHA-256 寻址的微调权重池，后续合成该用户任意歌曲直接本地命中，免重复上传 380MB
        try:
            ft_cache_dir = self.repo_root / "assets" / "seedvc_ft_cache"
            ft_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_dest = ft_cache_dir / f"{ft_sha}.pth"
            if not cache_dest.is_file():
                tmp_copy = ft_cache_dir / f"{ft_sha}.pth.tmp"
                shutil.copy2(ft_pth, tmp_copy)
                tmp_copy.replace(cache_dest)
        except Exception:
            pass

        out_arts: Dict[str, Any] = {
            "seedvc_ft_pth": {
                "filename": "seedvc_ft.pth",
                "sha256": ft_sha,
                "size_bytes": ft_pth.stat().st_size,
                "download_path": f"/api/v1/jobs/{job_id}/artifacts/seedvc_ft.pth",
            }
        }
        if ft_meta.is_file():
            out_arts["seedvc_ft_meta"] = {
                "filename": "seedvc_ft_meta.json",
                "sha256": sha256_file(ft_meta),
                "size_bytes": ft_meta.stat().st_size,
                "download_path": f"/api/v1/jobs/{job_id}/artifacts/seedvc_ft_meta.json",
            }
        return out_arts

    def _run_job_thread(self, job_id: str, sample_audio_path: Path) -> None:
        stage = "PREPROCESSING"
        try:
            job = self.get_job(job_id)
            assert job is not None
            exp_name = job["exp_name"]
            tc = job["train_config"] or {}
            oc = job["onnx_config"] or {}
            train_mode = str(tc.get("trainMode", tc.get("train_mode", "rvc_only"))).strip().lower()
            if train_mode not in ("rvc_only", "seedvc_only", "rvc_and_seedvc"):
                train_mode = "rvc_only"

            if train_mode == "seedvc_only":
                stage = "TRAINING"
                t_ft = _env_timeout("VG_AGENT_STAGE_TIMEOUT_SEEDVC_FT", 7200)
                export_dir = self.exports_dir / exp_name
                self._update_job(
                    job_id,
                    status="TRAINING",
                    stage_message="正在启动 Seed-VC 专属音色微调任务...",
                    progress_pct=5,
                )
                ft_artifacts = self._run_seedvc_finetune(
                    job_id=job_id,
                    exp_name=exp_name,
                    sample_audio_path=sample_audio_path,
                    export_dir=export_dir,
                    tc=tc,
                    pct_lo=6,
                    pct_hi=94,
                    timeout_sec=t_ft,
                )
                self._update_job(
                    job_id,
                    status="READY_FOR_DOWNLOAD",
                    stage_message="Seed-VC 专属音色微调完成，等待业务后台拉取落盘",
                    progress_pct=96,
                    artifacts=ft_artifacts,
                    finished_at=int(time.time()),
                )
                return

            self._preflight_check_onnx_deps()

            sr = str(tc.get("sampleRate", tc.get("sample_rate", "40k"))).lower()
            if sr not in SR_MAP:
                sr = "40k"
            sr_hz = SR_MAP[sr]
            version = str(tc.get("version", "v2")).lower()
            if_f0 = bool(tc.get("ifF0", tc.get("if_f0", True)))
            f0_method = str(tc.get("f0Method", tc.get("f0_method", "rmvpe"))).lower()
            cpu_threads = _clamp_int(tc.get("cpuThreads", tc.get("cpu_threads", 6)), 6, 1, 32)
            total_epoch = _clamp_int(tc.get("totalEpoch", tc.get("total_epoch", 200)), 200, 1, 2000)
            save_every_epoch = _clamp_int(
                tc.get("saveEveryEpoch", tc.get("save_every_epoch", 5)), 5, 1, total_epoch
            )
            batch_size = _clamp_int(tc.get("batchSize", tc.get("batch_size", 8)), 8, 1, 64)
            speaker_id = _clamp_int(tc.get("speakerId", tc.get("speaker_id", 0)), 0, 0, 108)
            gpus = str(tc.get("gpus", "0")).strip()
            gpus_rmvpe = str(tc.get("gpusRmvpe", tc.get("gpus_rmvpe", "0"))).strip()
            save_latest = bool(tc.get("saveLatestOnly", tc.get("save_latest_only", True)))
            cache_gpu = bool(tc.get("cacheGpu", tc.get("cache_gpu", False)))
            save_small = bool(tc.get("saveSmallWeights", tc.get("save_small_weights", False)))
            prefix = "assets/pretrained_v2/" if version == "v2" else "assets/pretrained/"
            f0_tag = "f0" if if_f0 else ""
            pretrained_g = self._safe_pretrained_path(
                str(tc.get("pretrainedG", "") or f"{prefix}{f0_tag}G{sr}.pth").strip()
            )
            pretrained_d = self._safe_pretrained_path(
                str(tc.get("pretrainedD", "") or f"{prefix}{f0_tag}D{sr}.pth").strip()
            )
            t_prep = _env_timeout("VG_AGENT_STAGE_TIMEOUT_PREPROCESS", 1800)
            t_ext = _env_timeout("VG_AGENT_STAGE_TIMEOUT_EXTRACT", 1800)
            t_train = _env_timeout("VG_AGENT_STAGE_TIMEOUT_TRAIN", 43200)
            t_onnx = _env_timeout("VG_AGENT_STAGE_TIMEOUT_ONNX", 900)

            has_gpu = bool(query_gpu_info())
            # Stage 2（RMVPE F0 与 HuBERT ContentVec 特征提取）强制全精度 FP32：
            # 1) 5 分钟干声仅多耗时 ~2s，却能与端侧/切歌侧 FP32 .vgfeat 特征分布 100% 同精度对齐；
            # 2) 同时规避 GTX 16 系/Pascal 等显卡在 FP16 特征提取中出现 NaN 或精度劣化。
            # （Stage 3 train.py 仍由 configs/config.py get_training_dtype() 按显卡架构自动启用 AMP FP16/FP32）
            extract_is_half = "False"
            device_str = "cuda" if has_gpu else "cpu"

            exp_dir = self.repo_root / "logs" / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)
            trainset_dir = sample_audio_path.parent

            # Stage 1: 数据切分预处理（stdout 写独立 console 日志，避免与 preprocess.py 自身写 preprocess.log 冲突/重复）
            stage = "PREPROCESSING"
            self._update_job(job_id, status="PREPROCESSING", stage_message="Stage 1/4: 干声切分与重采样预处理...", progress_pct=6)
            prep_log = exp_dir / "preprocess.log"
            prep_console = exp_dir / "agent_preprocess_console.log"
            prep_log.write_text("", encoding="utf-8")
            p_prep = self._spawn(
                [
                    self.python_exe,
                    "train/preprocess.py",
                    str(trainset_dir),
                    str(sr_hz),
                    str(cpu_threads),
                    str(exp_dir),
                    "False",
                    "3.7",
                ],
                console_log=prep_console,
            )
            self._wait_procs(job_id, [p_prep], prep_log, "数据切分", fallback_log=prep_console, timeout_sec=t_prep)

            # Stage 2: F0 与 HuBERT 特征提取
            stage = "EXTRACTING"
            self._update_job(job_id, status="EXTRACTING", stage_message="Stage 2/4: 提取音高 F0 与 HuBERT 特征...", progress_pct=14)
            feat_log = exp_dir / "extract_f0_feature.log"
            feat_console = exp_dir / "agent_extract_console.log"
            feat_log.write_text("", encoding="utf-8")

            if if_f0:
                # 同一张物理卡去重（例如历史配置遗留的 "0-0" -> ["0"]），避免同卡并发两个 RMVPE CUDA 进程引发驱动自旋死锁
                rmvpe_devs = list(dict.fromkeys(g.strip() for g in gpus_rmvpe.split("-") if g.strip())) if has_gpu else []
                f0_procs: List[subprocess.Popen] = []
                f0_fallback_log = feat_console
                if f0_method == "pm" or not rmvpe_devs:
                    f0_procs.append(
                        self._spawn(
                            [self.python_exe, "train/dataset/extract_f0.py", "cpu", str(exp_dir), str(cpu_threads), f0_method],
                            console_log=feat_console,
                        )
                    )
                else:
                    cnt = len(rmvpe_devs)
                    for idx, g in enumerate(rmvpe_devs):
                        f0_log_i = exp_dir / f"agent_f0_{idx}.log"
                        if idx == 0:
                            f0_fallback_log = f0_log_i
                        f0_procs.append(
                            self._spawn(
                                [
                                    self.python_exe,
                                    "train/dataset/extract_f0.py",
                                    "cuda",
                                    str(cnt),
                                    str(idx),
                                    str(g),
                                    str(exp_dir),
                                    extract_is_half,
                                ],
                                console_log=f0_log_i,
                            )
                        )
                self._wait_procs(job_id, f0_procs, feat_log, "F0 提取", fallback_log=f0_fallback_log, timeout_sec=t_ext)

            feat_gpus = list(dict.fromkeys(g.strip() for g in gpus.split("-") if g.strip())) if has_gpu else []
            hub_procs: List[subprocess.Popen] = []
            hub_fallback_log = feat_console
            if feat_gpus:
                cnt = len(feat_gpus)
                for idx, g in enumerate(feat_gpus):
                    hub_log_i = exp_dir / f"agent_hubert_{idx}.log"
                    if idx == 0:
                        hub_fallback_log = hub_log_i
                    hub_procs.append(
                        self._spawn(
                            [
                                self.python_exe,
                                "train/dataset/extract_hubert_feature.py",
                                device_str,
                                str(cnt),
                                str(idx),
                                str(g),
                                str(exp_dir),
                                version,
                                extract_is_half,
                            ],
                            console_log=hub_log_i,
                        )
                    )
            else:
                hub_procs.append(
                    self._spawn(
                        [
                            self.python_exe,
                            "train/dataset/extract_hubert_feature.py",
                            "cpu",
                            "1",
                            "0",
                            str(exp_dir),
                            version,
                            "False",
                        ],
                        console_log=feat_console,
                    )
                )
            self._wait_procs(job_id, hub_procs, feat_log, "HuBERT 特征提取", fallback_log=hub_fallback_log, timeout_sec=t_ext)

            # Stage 3: RVC v2 训练 -> .pth
            stage = "TRAINING"
            self._update_job(
                job_id,
                status="TRAINING",
                stage_message=f"Stage 3/4: 启动 RVC v2 训练 (0/{total_epoch} Epoch)...",
                progress_pct=20,
            )
            self._prepare_filelist_and_config(exp_name, sr, if_f0, version, speaker_id)
            train_log = exp_dir / "train.log"
            train_console = exp_dir / "agent_train_console.log"
            train_log.write_text("", encoding="utf-8")

            train_cmd = [
                self.python_exe,
                "train/train.py",
                "-e", exp_name,
                "-sr", sr,
                "-f0", "1" if if_f0 else "0",
                "-bs", str(batch_size),
                "-te", str(total_epoch),
                "-se", str(save_every_epoch),
                "-l", "1" if save_latest else "0",
                "-c", "1" if cache_gpu else "0",
                "-sw", "1" if save_small else "0",
                "-v", version,
            ]
            if gpus and has_gpu:
                train_cmd.extend(["-g", gpus])
            if pretrained_g:
                train_cmd.extend(["-pg", pretrained_g])
            if pretrained_d:
                train_cmd.extend(["-pd", pretrained_d])

            p_train = self._spawn(train_cmd, console_log=train_console)
            self._wait_procs(
                job_id,
                [p_train],
                train_log,
                "模型训练",
                parse_epoch=True,
                total_epoch=total_epoch,
                fallback_log=train_console,
                timeout_sec=t_train,
            )

            pth_path = self.repo_root / "assets" / "weights" / f"{exp_name}.pth"
            if not pth_path.is_file():
                candidates = sorted(
                    (self.repo_root / "assets" / "weights").glob(f"{exp_name}*.pth"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if not candidates:
                    raise FileNotFoundError(f"训练结束但未在 assets/weights/ 找到 {exp_name}.pth")
                pth_path = candidates[0]

            # Stage 4: .pth -> FP32 generator.onnx + manifest.json
            stage = "EXPORTING_ONNX"
            self._update_job(
                job_id,
                status="EXPORTING_ONNX",
                stage_message="Stage 4/4: 导出单文件 FP32 generator.onnx 并校验数值一致性...",
                current_epoch=total_epoch,
                progress_pct=88,
            )
            export_dir = self.exports_dir / exp_name
            export_dir.mkdir(parents=True, exist_ok=True)
            onnx_log = export_dir / "export_onnx.log"
            onnx_log.write_text("", encoding="utf-8")

            verify_eq = bool(oc.get("verifyEquivalence", oc.get("verify_equivalence", True)))
            dynamic_frames = bool(oc.get("dynamicFrames", oc.get("dynamic_frames", True)))
            bundle_id = f"rvc-v2-u{job['user_id']}-vm{job['voice_model_id']}-{sr}"
            onnx_cmd = [
                self.python_exe,
                "compute_agent/pth_to_onnx.py",
                "--pth", str(pth_path),
                "--out", str(export_dir),
                "--bundle-id", bundle_id,
            ]
            if not dynamic_frames:
                onnx_cmd.append("--static-frames")
            if not verify_eq:
                onnx_cmd.append("--skip-verify")

            p_onnx = self._spawn(onnx_cmd, console_log=onnx_log)
            self._wait_procs(job_id, [p_onnx], onnx_log, "ONNX 导出", timeout_sec=t_onnx)

            gen_path = export_dir / "generator.onnx"
            man_path = export_dir / "manifest.json"
            if not gen_path.is_file() or not man_path.is_file():
                raise FileNotFoundError("ONNX 导出脚本已退出但缺少 generator.onnx 或 manifest.json")

            artifacts = {
                "generator_onnx": {
                    "filename": "generator.onnx",
                    "sha256": sha256_file(gen_path),
                    "size_bytes": gen_path.stat().st_size,
                    "download_path": f"/api/v1/jobs/{job_id}/artifacts/generator.onnx",
                },
                "manifest_json": {
                    "filename": "manifest.json",
                    "sha256": sha256_file(man_path),
                    "size_bytes": man_path.stat().st_size,
                    "download_path": f"/api/v1/jobs/{job_id}/artifacts/manifest.json",
                },
            }
            if train_mode == "rvc_and_seedvc":
                stage = "TRAINING"
                t_ft = _env_timeout("VG_AGENT_STAGE_TIMEOUT_SEEDVC_FT", 7200)
                self._update_job(
                    job_id,
                    status="TRAINING",
                    stage_message="RVC 模型导出完成，继续执行 Seed-VC 专属音色微调...",
                    progress_pct=88,
                )
                ft_artifacts = self._run_seedvc_finetune(
                    job_id=job_id,
                    exp_name=exp_name,
                    sample_audio_path=sample_audio_path,
                    export_dir=export_dir,
                    tc=tc,
                    pct_lo=88,
                    pct_hi=95,
                    timeout_sec=t_ft,
                )
                artifacts.update(ft_artifacts)

            self._update_job(
                job_id,
                status="READY_FOR_DOWNLOAD",
                stage_message=(
                    "RVC FP32 ONNX 与 Seed-VC 专属微调权重均已导出完成，等待业务后台拉取落盘"
                    if train_mode == "rvc_and_seedvc"
                    else "训练与 FP32 ONNX 导出完成，等待业务后台拉取落盘"
                ),
                progress_pct=96,
                artifacts=artifacts,
                finished_at=int(time.time()),
            )
        except InterruptedError as exc:
            self._update_job(
                job_id,
                status="CANCELLED",
                stage_message="任务已取消",
                error_stage=stage,
                error_message=str(exc),
                finished_at=int(time.time()),
            )
        except Exception as exc:
            cur = self.get_job(job_id) or {}
            prev_tail = str(cur.get("log_tail") or "").strip()
            err_line = f"[ERROR][{stage}] {type(exc).__name__}: {exc}"
            combined_tail = f"{prev_tail}\n{err_line}" if prev_tail else traceback.format_exc()
            self._update_job(
                job_id,
                status="FAILED",
                stage_message=f"阶段 {stage} 失败",
                error_stage=stage,
                error_message=str(exc)[:1000],
                log_tail=combined_tail[-8000:],
                finished_at=int(time.time()),
            )
        finally:
            leftover: List[subprocess.Popen] = []
            with self._lock:
                if self._active_job_id == job_id:
                    leftover = list(self._active_procs)
                    self._active_job_id = None
                    self._active_exp_name = None
                    self._active_procs = []
                    self._cancel_requested = False
            for p in leftover:
                terminate_process_tree(p)
                fh = getattr(p, "_vg_log_handle", None)
                if fh is not None:
                    try:
                        fh.close()
                    except Exception:
                        pass
