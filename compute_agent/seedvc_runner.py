# -*- coding: utf-8 -*-
"""
Single-concurrency Cloud Synthesis Lane runner for myrvc Compute Agent (Seed-VC):
executes Seed-VC 44.1kHz Singing DiT + BigVGAN v2 + Studio Vocal Mastering
in an isolated child subprocess so GPU VRAM, host RAM, and file descriptors are always
100% reclaimed after every song.
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from compute_agent.cache_cleaner import validate_managed_synth_key
from compute_agent.job_runner import _tail_text, sha256_file
from compute_agent.media_runner import download_source_url_streaming, redact_urls_in_text
from compute_agent.process_guard import assign_child_to_kill_on_close
from compute_agent.seedvc_engine import check_seedvc_models_status
from compute_agent.webui_manager import terminate_process_tree

MAX_CACHED_SYNTH_JOBS = 100
SYNTH_STAGE_RE = re.compile(r"^\[SYNTH_STAGE\]\s+([A-Z_]+)\s*\|\s*(\d+)\s*\|\s*(.*)$")
ALLOWED_SYNTH_ARTIFACTS = {
    "baked_vocal.mp3",
    "clean_ref.wav",
    "meta.json",
}


class SeedVcJobRunner:
    """Seed-VC 云端离线合成车道调度器（车道内严格串行 max=1，支持与训练车道并行或互斥）。"""

    def __init__(
        self,
        repo_root: Path,
        python_exe: str,
        training_busy_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.python_exe = python_exe
        self.training_busy_fn = training_busy_fn
        self.jobs_dir = self.repo_root / "compute_agent_synth_jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.synth_dir = self.repo_root / "synth_jobs"
        self.synth_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._active_job_key: Optional[str] = None
        self._active_proc: Optional[subprocess.Popen] = None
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
                prev = data.get("status")
                if prev in ("ACCEPTED", "DOWNLOADING", "CLEANING_REF", "SYNTHESIZING", "MASTERING"):
                    data["status"] = "FAILED"
                    data["error_stage"] = prev
                    data["error_message"] = "算力机代理重启，原 Seed-VC 云端合成任务已中断"
                    data["finished_at"] = int(time.time())
                    self._save_job_unlocked(data)
                if idx < MAX_CACHED_SYNTH_JOBS:
                    self._jobs[jid] = data
            except Exception:
                pass

    def _evict_old_jobs_unlocked(self) -> None:
        if len(self._jobs) <= MAX_CACHED_SYNTH_JOBS:
            return
        candidates = [
            (jid, int(j.get("updated_at", 0)))
            for jid, j in self._jobs.items()
            if jid != self._active_job_id
            and j.get("status") in ("READY_FOR_DOWNLOAD", "FAILED", "CANCELLED")
        ]
        candidates.sort(key=lambda kv: kv[1])
        overflow = len(self._jobs) - MAX_CACHED_SYNTH_JOBS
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

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_job_id is not None

    def active_job_id(self) -> Optional[str]:
        with self._lock:
            return self._active_job_id

    def active_job_keys(self) -> Set[str]:
        with self._lock:
            return {self._active_job_key} if self._active_job_key else set()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        if not re.match(r"^[a-fA-F0-9_-]{8,64}$", str(job_id or "")):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return copy.deepcopy(job)
        jfile = self._job_file(job_id)
        if jfile.is_file():
            try:
                return json.loads(jfile.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def get_artifact_path(self, job_id: str, filename: str) -> Optional[Path]:
        if filename not in ALLOWED_SYNTH_ARTIFACTS:
            return None
        job = self.get_job(job_id)
        if not job:
            return None
        job_key = job.get("job_key")
        if not job_key:
            return None
        target = (self.synth_dir / job_key / "out" / filename).resolve()
        if not target.is_file():
            return None
        try:
            target.relative_to(self.synth_dir.resolve())
        except ValueError:
            return None
        return target

    def submit_job(
        self,
        job_key: str,
        user_id: int,
        master_song_id: int,
        voice_model_id: int,
        synthesis_config: Dict[str, Any],
        local_dry_path: Optional[Path] = None,
        local_ref_path: Optional[Path] = None,
        local_ft_ckpt_path: Optional[Path] = None,
        dry_vocal_url: Optional[str] = None,
        ref_vocal_url: Optional[str] = None,
        ft_ckpt_url: Optional[str] = None,
        ft_ckpt_sha256: Optional[str] = None,
        dry_ext: str = ".mp3",
        ref_ext: str = ".wav",
        allow_overlap: bool = True,
    ) -> Dict[str, Any]:
        clean_key = validate_managed_synth_key(job_key)
        with self._lock:
            if self._active_job_id is not None:
                raise RuntimeError(f"BUSY:{self._active_job_id}")
            if not allow_overlap and self.training_busy_fn and self.training_busy_fn():
                raise RuntimeError("BUSY:training_lane_active")
            remote_job_id = uuid.uuid4().hex[:16]
            job: Dict[str, Any] = {
                "remote_job_id": remote_job_id,
                "job_key": clean_key,
                "user_id": int(user_id),
                "master_song_id": int(master_song_id),
                "voice_model_id": int(voice_model_id),
                "status": "ACCEPTED",
                "stage_message": "Seed-VC 云端合成任务已受理，正在准备音频输入...",
                "progress_pct": 2,
                "synthesis_config": dict(synthesis_config or {}),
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
            self._active_job_key = clean_key
            self._active_proc = None
            self._cancel_requested = False
            self._save_job_unlocked(job)

        t = threading.Thread(
            target=self._run_job_thread,
            args=(
                remote_job_id,
                clean_key,
                local_dry_path,
                local_ref_path,
                local_ft_ckpt_path,
                dry_vocal_url,
                ref_vocal_url,
                ft_ckpt_url,
                ft_ckpt_sha256,
                dry_ext,
                ref_ext,
                dict(synthesis_config or {}),
            ),
            daemon=True,
        )
        t.start()
        return copy.deepcopy(job)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown synth remote_job_id: {job_id}")
            if self._active_job_id == job_id:
                self._cancel_requested = True
                proc = self._active_proc
                job["stage_message"] = "正在终止 Seed-VC 合成子进程..."
                self._save_job_unlocked(job)
            else:
                return copy.deepcopy(job)
        if proc is not None:
            terminate_process_tree(proc)
        return self.get_job(job_id) or {}

    def shutdown(self) -> None:
        with self._lock:
            self._cancel_requested = True
            proc = self._active_proc
            active_id = self._active_job_id
            if active_id and active_id in self._jobs:
                job = self._jobs[active_id]
                prev = job.get("status")
                if prev in ("ACCEPTED", "DOWNLOADING", "CLEANING_REF", "SYNTHESIZING", "MASTERING"):
                    job["status"] = "FAILED"
                    job["error_stage"] = prev
                    job["error_message"] = "算力机代理正常退出，已终止 Seed-VC 合成子进程"
                    job["finished_at"] = int(time.time())
                    try:
                        self._save_job_unlocked(job)
                    except Exception:
                        pass
            self._active_proc = None
        if proc is not None:
            terminate_process_tree(proc)

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(fields)
            self._save_job_unlocked(job)

    def _run_job_thread(
        self,
        job_id: str,
        job_key: str,
        local_dry_path: Optional[Path],
        local_ref_path: Optional[Path],
        local_ft_ckpt_path: Optional[Path],
        dry_vocal_url: Optional[str],
        ref_vocal_url: Optional[str],
        ft_ckpt_url: Optional[str],
        ft_ckpt_sha256: Optional[str],
        dry_ext: str,
        ref_ext: str,
        synthesis_config: Dict[str, Any],
    ) -> None:
        job_dir = self.synth_dir / job_key
        out_dir = job_dir / "out"
        log_path = job_dir / "synth.log"
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        stage = "ACCEPTED"

        try:
            st = check_seedvc_models_status(self.repo_root)
            if not st["ready"]:
                raise RuntimeError(
                    "算力机 Seed-VC 资产未就绪，缺失: " + ", ".join(st["missing"] + st["missing_deps"])
                )

            max_audio_bytes = max(20, int(os.environ.get("VG_AGENT_MAX_SYNTH_INPUT_MB", "250"))) * 1024 * 1024
            if local_dry_path is None:
                if not dry_vocal_url:
                    raise ValueError("缺少原唱干声输入（dry_vocal 文件或 dry_vocal_url）")
                stage = "DOWNLOADING"
                self._update_job(job_id, status="DOWNLOADING", progress_pct=4, stage_message="正在拉取原唱干声...")
                local_dry_path = job_dir / f"dry_vocal{dry_ext}"
                download_source_url_streaming(
                    dry_vocal_url, local_dry_path, max_bytes=max_audio_bytes, cancel_check=self._is_cancelled
                )

            if local_ref_path is None:
                if not ref_vocal_url:
                    raise ValueError("缺少用户参考干声输入（ref_vocal 文件或 ref_vocal_url）")
                stage = "DOWNLOADING"
                self._update_job(job_id, status="DOWNLOADING", progress_pct=6, stage_message="正在拉取用户参考干声...")
                local_ref_path = job_dir / f"ref_vocal{ref_ext}"
                download_source_url_streaming(
                    ref_vocal_url, local_ref_path, max_bytes=max_audio_bytes, cancel_check=self._is_cancelled
                )

            # Zero-shot is the production default; use a fine-tuned checkpoint only
            # when synthesis_config.seedvcUseFinetuned is explicitly true.
            use_ft = bool(synthesis_config.get("seedvcUseFinetuned", False))
            if not use_ft:
                local_ft_ckpt_path = None
                ft_ckpt_url = None
                ft_ckpt_sha256 = None

            # 按 SHA-256 优先命中算力机本地微调权重缓存；未命中时若下发了 R2 预签名 URL 则直拉并写入缓存
            clean_ft_sha = (ft_ckpt_sha256 or "").strip().lower()
            ft_cache_dir = self.repo_root / "assets" / "seedvc_ft_cache"
            if use_ft and local_ft_ckpt_path is None and re.match(r"^[a-f0-9]{64}$", clean_ft_sha):
                cached = ft_cache_dir / f"{clean_ft_sha}.pth"
                if cached.is_file() and cached.stat().st_size > 1024:
                    local_ft_ckpt_path = cached
                elif ft_ckpt_url:
                    stage = "DOWNLOADING"
                    self._update_job(job_id, status="DOWNLOADING", progress_pct=7, stage_message="正在从云存储直拉用户 Seed-VC 专属微调权重并缓存...")
                    ft_cache_dir.mkdir(parents=True, exist_ok=True)
                    max_ft_bytes = max(500, int(os.environ.get("VG_AGENT_MAX_FT_MB", "900"))) * 1024 * 1024
                    download_source_url_streaming(
                        ft_ckpt_url, cached, max_bytes=max_ft_bytes, timeout_sec=300, cancel_check=self._is_cancelled
                    )
                    if sha256_file(cached) != clean_ft_sha:
                        cached.unlink(missing_ok=True)
                        raise RuntimeError("云存储拉取的 Seed-VC 微调权重 SHA-256 校验失败")
                    local_ft_ckpt_path = cached

            if self._is_cancelled():
                raise InterruptedError("任务已被管理员取消")

            stage = "CLEANING_REF"
            self._update_job(
                job_id,
                status="CLEANING_REF",
                progress_pct=8,
                stage_message="正在启动 Seed-VC 隔离推理进程...",
            )

            cmd = [
                self.python_exe,
                "-u",
                "-m",
                "compute_agent.seedvc_cli",
                "--dry-vocal", str(local_dry_path),
                "--ref-vocal", str(local_ref_path),
                "--out-dir", str(out_dir),
                "--repo-root", str(self.repo_root),
                "--config-json", json.dumps(synthesis_config, ensure_ascii=False),
            ]
            if local_ft_ckpt_path and local_ft_ckpt_path.is_file():
                cmd.extend(["--ft-checkpoint", str(local_ft_ckpt_path)])

            proc_env = os.environ.copy()
            proc_env["PYTHONIOENCODING"] = "utf-8"
            proc_env["HF_HUB_OFFLINE"] = "1"
            proc_env["TRANSFORMERS_OFFLINE"] = "1"

            timeout_sec = max(180, int(os.environ.get("VG_AGENT_SYNTH_TIMEOUT_SEC", "1800")))
            t0 = time.monotonic()

            with log_path.open("wb") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    env=proc_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                assign_child_to_kill_on_close(proc)
                with self._lock:
                    self._active_proc = proc

                assert proc.stdout is not None
                timed_out = threading.Event()
                stop_watch = threading.Event()

                def _watchdog() -> None:
                    while not stop_watch.wait(5.0):
                        if proc.poll() is not None:
                            return
                        if time.monotonic() - t0 > timeout_sec:
                            timed_out.set()
                            terminate_process_tree(proc)
                            return

                wd = threading.Thread(target=_watchdog, daemon=True)
                wd.start()
                try:
                    for raw_line in iter(proc.stdout.readline, b""):
                        log_f.write(raw_line)
                        log_f.flush()
                        if timed_out.is_set() or time.monotonic() - t0 > timeout_sec:
                            timed_out.set()
                            terminate_process_tree(proc)
                            raise TimeoutError(f"Seed-VC 合成子进程超时 ({timeout_sec}s)")
                        if self._is_cancelled():
                            terminate_process_tree(proc)
                            raise InterruptedError("任务已被管理员取消")
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        m = SYNTH_STAGE_RE.match(line)
                        if m:
                            st_name = m.group(1).upper()
                            pct = max(0, min(99, int(m.group(2))))
                            msg = m.group(3).strip()
                            if st_name in ("CLEANING_REF", "SYNTHESIZING", "MASTERING"):
                                stage = st_name
                                self._update_job(
                                    job_id,
                                    status=st_name,
                                    progress_pct=pct,
                                    stage_message=msg,
                                    log_tail=_tail_text(log_path, 4000),
                                )
                    if timed_out.is_set():
                        raise TimeoutError(f"Seed-VC 合成子进程静默卡死超时 ({timeout_sec}s)，已自动强杀释放算力")
                finally:
                    stop_watch.set()
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

                rc = proc.wait()

            if self._is_cancelled():
                raise InterruptedError("任务已被管理员取消")
            if rc != 0:
                tail = _tail_text(log_path, 2000)
                raise RuntimeError(f"Seed-VC 子进程退出码 {rc}: {tail[-400:]}")

            baked_mp3 = out_dir / "baked_vocal.mp3"
            meta_json = out_dir / "meta.json"
            if not baked_mp3.is_file() or baked_mp3.stat().st_size < 1024:
                raise RuntimeError("Seed-VC 合成产物 baked_vocal.mp3 缺失或异常过小")

            artifacts: Dict[str, Any] = {
                "baked_vocal.mp3": {
                    "sha256": sha256_file(baked_mp3),
                    "size_bytes": baked_mp3.stat().st_size,
                }
            }
            if meta_json.is_file():
                artifacts["meta.json"] = {
                    "sha256": sha256_file(meta_json),
                    "size_bytes": meta_json.stat().st_size,
                }
                try:
                    artifacts["meta"] = json.loads(meta_json.read_text(encoding="utf-8"))
                except Exception:
                    pass

            self._update_job(
                job_id,
                status="READY_FOR_DOWNLOAD",
                progress_pct=100,
                stage_message="Seed-VC 云端合成与母带精修完成，等待业务端拉取入库",
                artifacts=artifacts,
                log_tail=_tail_text(log_path, 4000),
                finished_at=int(time.time()),
            )
        except InterruptedError as exc:
            self._update_job(
                job_id,
                status="CANCELLED",
                stage_message=str(exc),
                error_stage=stage,
                error_message=str(exc),
                log_tail=_tail_text(log_path, 4000),
                finished_at=int(time.time()),
            )
        except Exception as exc:
            safe_err = redact_urls_in_text(str(exc))
            self._update_job(
                job_id,
                status="FAILED",
                stage_message=f"Seed-VC 合成失败：{safe_err[:200]}",
                error_stage=stage,
                error_message=safe_err[:1000],
                log_tail=_tail_text(log_path, 4000),
                finished_at=int(time.time()),
            )
        finally:
            with self._lock:
                self._active_proc = None
                if self._active_job_id == job_id:
                    self._active_job_id = None
                    self._active_job_key = None
                    self._cancel_requested = False
