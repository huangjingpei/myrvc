# -*- coding: utf-8 -*-
"""
Single-concurrency Media Lane runner for myrvc Compute Agent:
executes song separation (4-stage MDX-Net) + .vgfeat + vocal_intervals.json extraction
in an isolated child subprocess so GPU VRAM, host RAM, and file descriptors are always
100% reclaimed after every song.

Zero R2 credentials or configuration exist on the compute node. When the source song
resides on R2, the backend sends a short-lived single-object GET pre-signed URL over
HMAC, which is validated against SSRF, downloaded with a strict streaming size ceiling,
and redacted before any log or state file write.
"""
from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
from urllib.parse import urlsplit, urlunsplit

from compute_agent.cache_cleaner import validate_managed_media_key
from compute_agent.job_runner import _tail_text, sha256_file
from compute_agent.lrc_generator import check_asr_status
from compute_agent.process_guard import assign_child_to_kill_on_close
from compute_agent.roformer_separator import check_roformer_models_status
from compute_agent.song_separator import BUILTIN_MODEL_SPECS
from compute_agent.vgfeat_extractor import check_vgfeat_models
from compute_agent.webui_manager import terminate_process_tree

MAX_CACHED_MEDIA_JOBS = 100
STAGE_LINE_RE = re.compile(r"^\[MEDIA_STAGE\]\s+([A-Z_]+)\s*\|\s*(\d+)\s*\|\s*(.*)$")
_URL_WITH_QUERY_RE = re.compile(r"https?://[^\s'\"<>)\]]+\?[^\s'\"<>)\]]+")
ALLOWED_MEDIA_ARTIFACTS = {
    "accomp.mp3",
    "accomp.wav",
    "features.vgfeat",
    "intervals.json",
    "lyrics.lrc",
    "meta.json",
    "clean_vocal.mp3",
}


def redact_url(raw_url: str) -> str:
    """剥离预签名 URL 的 query 签名参数与凭证，严禁签名落盘或出现在日志中。"""
    if not raw_url:
        return ""
    try:
        sp = urlsplit(raw_url.strip())
        host = sp.hostname or ""
        port_part = f":{sp.port}" if sp.port else ""
        return urlunsplit((sp.scheme, f"{host}{port_part}", sp.path, "<redacted>" if sp.query else "", ""))
    except Exception:
        return "<redacted-url>"


def redact_urls_in_text(text: str) -> str:
    """对任意文本/异常信息中的所有带 query 签名 URL 执行正则脱敏（覆盖 3xx 重定向新 URL）。"""
    if not text:
        return ""
    return _URL_WITH_QUERY_RE.sub(lambda m: redact_url(m.group(0)), text)


def validate_safe_source_url(raw_url: str) -> str:
    """SSRF 防护：仅允许 https（调试可设 VG_AGENT_ALLOW_HTTP_SOURCE=1），禁止私网/回环/链路本地/云元数据 IP。"""
    url = str(raw_url or "").strip()
    sp = urlsplit(url)
    allow_http = os.environ.get("VG_AGENT_ALLOW_HTTP_SOURCE", "0").strip() == "1"
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if sp.scheme.lower() not in allowed_schemes:
        raise ValueError(f"不允许的 source_url 协议: {sp.scheme!r}（仅允许 {allowed_schemes}）")
    host = (sp.hostname or "").strip()
    if not host or sp.username or sp.password:
        raise ValueError("source_url 主机名无效或包含内联凭证")

    def _check_ip(ip_obj: ipaddress._BaseAddress) -> None:
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"SSRF 防护拦截内网/保留地址: {host} -> {ip_obj}")

    try:
        _check_ip(ipaddress.ip_address(host))
        return url
    except ValueError as exc:
        if "SSRF" in str(exc):
            raise

    port = sp.port or (443 if sp.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise RuntimeError(f"SOURCE_DOWNLOAD_FAILED: 无法解析域名 {host}: {exc}") from exc
    if not infos:
        raise RuntimeError(f"SOURCE_DOWNLOAD_FAILED: 域名无解析结果 {host}")
    for _, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0].split("%", 1)[0]
        _check_ip(ipaddress.ip_address(ip_str))
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_safe_source_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def download_source_url_streaming(
    raw_url: str,
    dest_path: Path,
    max_bytes: int,
    timeout_sec: int = 120,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> int:
    safe_url = validate_safe_source_url(raw_url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(safe_url, method="GET", headers={"User-Agent": "VocalGenie-ComputeAgent/1.0"})
    written = 0
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status < 200 or status >= 300:
                raise RuntimeError(f"SOURCE_DOWNLOAD_FAILED: HTTP {status}")
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise ValueError(f"原曲大小超限: {int(cl)} bytes > {max_bytes} bytes")
            with tmp_path.open("wb") as out:
                while True:
                    if cancel_check and cancel_check():
                        raise InterruptedError("任务已被管理员取消")
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(f"原曲流式下载超出上限 ({max_bytes // (1024 * 1024)} MB)")
                    out.write(chunk)
        if written == 0:
            raise RuntimeError("SOURCE_DOWNLOAD_FAILED: 下载到空文件")
        tmp_path.replace(dest_path)
        return written
    except InterruptedError:
        tmp_path.unlink(missing_ok=True)
        raise
    except ValueError:
        tmp_path.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"SOURCE_DOWNLOAD_FAILED: HTTP {exc.code} ({redact_url(raw_url)})") from exc
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        safe_err = redact_urls_in_text(str(exc))
        if safe_err.startswith("SOURCE_DOWNLOAD_FAILED:"):
            raise RuntimeError(safe_err) from exc
        raise RuntimeError(f"SOURCE_DOWNLOAD_FAILED: {type(exc).__name__}: {safe_err}") from exc


def check_media_models_status(repo_root: Path, sep_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    sep_dir = Path(repo_root) / "assets" / "separation"
    required_sep = ("voc_ft", "inst_hq3", "kara_2", "reverb_hq")
    missing_sep = [
        f"assets/separation/{BUILTIN_MODEL_SPECS[k].filename}"
        for k in required_sep
        if not (sep_dir / BUILTIN_MODEL_SPECS[k].filename).is_file()
    ]
    rf = check_roformer_models_status(repo_root, sep_cfg)
    vf = check_vgfeat_models(repo_root)
    asr = check_asr_status(repo_root)
    auto_dl = os.environ.get("VG_AGENT_AUTO_DOWNLOAD_SEP_MODELS", "0").strip() == "1"
    mdx_ready = len(missing_sep) == 0 or auto_dl
    rf_ready = bool(rf["ready"])
    engine = str((sep_cfg or {}).get("separatorEngine", "mdx_multistage") or "mdx_multistage").strip().lower()
    if sep_cfg is not None and engine == "roformer_multistage":
        active_sep_ready = rf_ready
    elif sep_cfg is not None:
        active_sep_ready = mdx_ready
    else:
        active_sep_ready = mdx_ready or rf_ready
    return {
        "ready": bool(active_sep_ready and vf["ready"]),
        "separation_ready": len(missing_sep) == 0,
        "missing_separation": missing_sep,
        "roformer_ready": rf["files_ready"],
        "missing_roformer": rf["missing"],
        "roformer_models": rf["models"],
        "vgfeat_ready": vf["ready"],
        "vgfeat_backend": vf["backend"],
        "missing_vgfeat": vf["missing"],
        "asr_ready": asr["ready"],
        "asr_installed": asr["installed"],
        "asr_local_ready": asr["local_ready"],
        "asr_model": asr["model"],
        "asr_available_models": asr.get("available_local_models", []),
    }


class MediaJobRunner:
    """切歌与 .vgfeat 特征提取车道调度器（车道内严格串行 max=1，支持与训练车道双车道/互斥切换）。"""

    def __init__(
        self,
        repo_root: Path,
        python_exe: str,
        training_busy_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.python_exe = python_exe
        self.training_busy_fn = training_busy_fn
        self.jobs_dir = self.repo_root / "compute_agent_media_jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir = self.repo_root / "media_jobs"
        self.media_dir.mkdir(parents=True, exist_ok=True)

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
                if prev in ("ACCEPTED", "DOWNLOADING", "SEPARATING", "ENCODING", "EXTRACTING_VGFEAT"):
                    data["status"] = "FAILED"
                    data["error_stage"] = prev
                    data["error_message"] = "算力机代理重启，原歌曲分离任务已中断"
                    data["finished_at"] = int(time.time())
                    self._save_job_unlocked(data)
                if idx < MAX_CACHED_MEDIA_JOBS:
                    self._jobs[jid] = data
            except Exception:
                pass

    def _evict_old_jobs_unlocked(self) -> None:
        if len(self._jobs) <= MAX_CACHED_MEDIA_JOBS:
            return
        candidates = [
            (jid, int(j.get("updated_at", 0)))
            for jid, j in self._jobs.items()
            if jid != self._active_job_id
            and j.get("status") in ("READY_FOR_DOWNLOAD", "FAILED", "CANCELLED")
        ]
        candidates.sort(key=lambda kv: kv[1])
        overflow = len(self._jobs) - MAX_CACHED_MEDIA_JOBS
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
        if filename not in ALLOWED_MEDIA_ARTIFACTS:
            return None
        job = self.get_job(job_id)
        if not job:
            return None
        job_key = job.get("job_key")
        if not job_key:
            return None
        target = (self.media_dir / job_key / "out" / filename).resolve()
        if not target.is_file():
            return None
        try:
            target.relative_to(self.media_dir.resolve())
        except ValueError:
            return None
        return target

    def submit_job(
        self,
        job_key: str,
        master_song_id: int,
        separation_config: Dict[str, Any],
        local_source_path: Optional[Path] = None,
        source_url: Optional[str] = None,
        source_ext: str = ".mp3",
        allow_overlap: bool = True,
    ) -> Dict[str, Any]:
        clean_key = validate_managed_media_key(job_key)
        if not local_source_path and not source_url:
            raise ValueError("必须提供 source_url 或上传原曲二进制 Body")
        if source_url:
            validate_safe_source_url(source_url)

        with self._lock:
            if self._active_job_id is not None:
                raise RuntimeError(f"BUSY:MEDIA:{self._active_job_id}")
            if not allow_overlap and self.training_busy_fn and self.training_busy_fn():
                raise RuntimeError("BUSY:TRAIN_LANE")
            remote_job_id = uuid.uuid4().hex[:16]
            job: Dict[str, Any] = {
                "remote_job_id": remote_job_id,
                "job_key": clean_key,
                "master_song_id": int(master_song_id),
                "transfer_mode": "R2_PRESIGN" if source_url else "STREAM_PUSH",
                "source_url_redacted": redact_url(source_url) if source_url else None,
                "status": "ACCEPTED",
                "stage_message": "切歌任务已受理，准备执行...",
                "progress_pct": 2,
                "separation_config": separation_config,
                "artifacts": {},
                "meta": {},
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
            target=self._run_thread,
            args=(remote_job_id, clean_key, separation_config, local_source_path, source_url, source_ext),
            daemon=True,
        )
        t.start()
        return copy.deepcopy(job)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        proc: Optional[subprocess.Popen] = None
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown media remote_job_id: {job_id}")
            if self._active_job_id == job_id:
                self._cancel_requested = True
                proc = self._active_proc
                job["stage_message"] = "正在停止切歌子进程..."
                self._save_job_unlocked(job)
            else:
                return copy.deepcopy(job)
        if proc is not None:
            terminate_process_tree(proc)
        return self.get_job(job_id) or {}

    def shutdown(self) -> None:
        proc: Optional[subprocess.Popen] = None
        with self._lock:
            self._cancel_requested = True
            proc = self._active_proc
            aid = self._active_job_id
            if aid and aid in self._jobs:
                job = self._jobs[aid]
                prev = job.get("status")
                if prev in ("ACCEPTED", "DOWNLOADING", "SEPARATING", "ENCODING", "EXTRACTING_VGFEAT"):
                    job["status"] = "FAILED"
                    job["stage_message"] = "算力机代理停止，任务已终止"
                    job["error_stage"] = prev
                    job["error_message"] = "算力机代理正常退出，已回收切歌子进程"
                    job["finished_at"] = int(time.time())
                    try:
                        self._save_job_unlocked(job)
                    except Exception:
                        pass
            self._active_proc = None
        if proc is not None:
            terminate_process_tree(proc)
            fh = getattr(proc, "_vg_log_handle", None)
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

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

    def _run_thread(
        self,
        job_id: str,
        job_key: str,
        sep_cfg: Dict[str, Any],
        local_source_path: Optional[Path],
        source_url: Optional[str],
        source_ext: str,
    ) -> None:
        stage = "DOWNLOADING"
        job_dir = self.media_dir / job_key
        out_dir = job_dir / "out"
        work_dir = job_dir / "work"
        console_log = job_dir / "pipeline.log"
        log_fh = None
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            # 1. 按当前任务选择的分离引擎做模型预检（互不阻断：缺 RoFormer 不影响老 MDX-Net）
            engine = str((sep_cfg or {}).get("separatorEngine", "mdx_multistage") or "mdx_multistage").strip().lower()
            m_status = check_media_models_status(self.repo_root, sep_cfg or {})
            if not m_status["ready"]:
                if engine == "roformer_multistage":
                    missing = m_status["missing_roformer"] + m_status["missing_vgfeat"]
                    hint = "（可在算力机 myrvc 根目录执行: python compute_agent/roformer_separator.py --download 或 --download-all）" if m_status["missing_roformer"] else ""
                else:
                    missing = m_status["missing_separation"] + m_status["missing_vgfeat"]
                    hint = ""
                raise FileNotFoundError(
                    f"算力机缺少分离或特征模型文件：{', '.join(missing[:6])}{hint}"
                )

            # 2. 获取原曲（R2 短时预签名直拉，不落明文签名；或使用后端已推送的本地文件）
            if source_url:
                stage = "DOWNLOADING"
                redacted = redact_url(source_url)
                self._update_job(
                    job_id,
                    status="DOWNLOADING",
                    stage_message=f"正在通过短时预签名直拉原曲 ({redacted})...",
                    progress_pct=6,
                )
                max_mb = max(10, int(os.environ.get("VG_AGENT_MAX_SONG_MB", "150")))
                src_path = job_dir / f"source{source_ext}"
                dl_bytes = download_source_url_streaming(
                    source_url,
                    src_path,
                    max_bytes=max_mb * 1024 * 1024,
                    timeout_sec=120,
                    cancel_check=self._is_cancelled,
                )
                self._update_job(
                    job_id,
                    stage_message=f"原曲拉取完成 ({dl_bytes / (1024 * 1024):.1f} MB)，启动独立分离进程...",
                    progress_pct=10,
                )
            else:
                assert local_source_path is not None
                src_path = local_source_path
                if not src_path.is_file():
                    raise FileNotFoundError(f"上传的原曲文件不存在: {src_path}")

            if self._is_cancelled():
                raise InterruptedError("任务已被管理员取消")

            # 3. 写入配置快照并启动独立子进程（退出即 100% 释放 VRAM/RAM）
            stage = "SEPARATING"
            self._update_job(job_id, status="SEPARATING", stage_message="启动 4 阶段人声/伴奏分离...", progress_pct=11)
            cfg_file = job_dir / "sep_config.json"
            cfg_file.write_text(json.dumps(sep_cfg or {}, ensure_ascii=False, indent=2), encoding="utf-8")

            proc_env = os.environ.copy()
            proc_env["PYTHONIOENCODING"] = "utf-8"
            proc_env["RVC_CUDA_GRAPH"] = "0"
            if os.name == "nt":
                # 启动切歌子进程前把虚拟环境的 nvidia/*/bin 与 torch/lib 置于 PATH 最前，
                # 确保 onnxruntime-gpu 1.18 (cu118) 优先加载 .venv 自带的 CUDA 11.8 / cuDNN 8 DLL 而非系统错配 CUDA_PATH
                py_p = Path(self.python_exe).resolve()
                sp_candidates = [
                    py_p.parent.parent / "Lib" / "site-packages",
                    py_p.parent / "Lib" / "site-packages",
                ]
                dll_dirs: List[str] = []
                for sp in sp_candidates:
                    nv_root = sp / "nvidia"
                    if nv_root.is_dir():
                        for name in ("cuda_runtime", "cublas", "cufft", "cuda_nvrtc", "cudnn"):
                            bdir = nv_root / name / "bin"
                            if bdir.is_dir():
                                dll_dirs.append(str(bdir))
                        for child in sorted(nv_root.iterdir()):
                            bdir = child / "bin"
                            if bdir.is_dir() and str(bdir) not in dll_dirs:
                                dll_dirs.append(str(bdir))
                    tlib = sp / "torch" / "lib"
                    if tlib.is_dir() and str(tlib) not in dll_dirs:
                        dll_dirs.append(str(tlib))
                if dll_dirs:
                    proc_env["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + proc_env.get("PATH", "")
            log_fh = console_log.open("wb")
            kwargs: Dict[str, Any] = {
                "cwd": str(self.repo_root),
                "env": proc_env,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            cmd = [
                self.python_exe,
                "compute_agent/song_pipeline_cli.py",
                "--source",
                str(src_path),
                "--out",
                str(out_dir),
                "--config-json",
                str(cfg_file),
            ]
            proc = subprocess.Popen(cmd, **kwargs)
            assign_child_to_kill_on_close(proc)
            proc._vg_log_handle = log_fh  # type: ignore[attr-defined]
            with self._lock:
                self._active_proc = proc

            timeout_sec = max(120, int(os.environ.get("VG_AGENT_MEDIA_TIMEOUT_SEC", "1500")))
            t_start = time.monotonic()
            last_flush = t_start
            last_tail = ""
            while True:
                if self._is_cancelled():
                    terminate_process_tree(proc)
                    raise InterruptedError("任务已被管理员取消")
                if (time.monotonic() - t_start) > timeout_sec:
                    terminate_process_tree(proc)
                    raise TimeoutError(f"切歌任务超过安全时限 ({timeout_sec}s)，已强制终止子进程")
                done = proc.poll() is not None
                tail = _tail_text(console_log, 6000)
                now_m = time.monotonic()
                if tail and (tail != last_tail or (now_m - last_flush) >= 10.0 or done):
                    updates: Dict[str, Any] = {"log_tail": tail}
                    for line in reversed(tail.splitlines()):
                        m = STAGE_LINE_RE.match(line.strip())
                        if m:
                            st, pct_s, msg = m.group(1), m.group(2), m.group(3).strip()
                            if st in ("SEPARATING", "ENCODING", "EXTRACTING_VGFEAT"):
                                stage = st
                                updates["status"] = st
                            updates["progress_pct"] = max(10, min(95, int(pct_s)))
                            if msg:
                                updates["stage_message"] = msg[:240]
                            break
                    self._update_job(job_id, **updates)
                    last_tail = tail
                    last_flush = now_m
                if done:
                    break
                time.sleep(1.0)

            if proc.returncode != 0:
                tail = _tail_text(console_log, 4000)
                raise RuntimeError(f"切歌流水线异常退出 (exit={proc.returncode}): {tail[-800:]}")

            meta_path = out_dir / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError("切歌子进程已退出但缺少 out/meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            accomp_name = str(meta.get("accomp_filename") or "accomp.mp3")
            accomp_path = out_dir / accomp_name
            vf_path = out_dir / "features.vgfeat"
            iv_path = out_dir / "intervals.json"
            if not accomp_path.is_file() or not vf_path.is_file():
                raise FileNotFoundError("缺少输出产物 accomp 或 features.vgfeat")

            # 立刻删除源音频与中间 work 目录，只留 ~15MB 最终产物等待后台拉取
            try:
                src_path.unlink(missing_ok=True)
                if work_dir.is_dir():
                    shutil.rmtree(work_dir, ignore_errors=True)
            except OSError:
                pass

            artifacts: Dict[str, Any] = {
                "accomp": {
                    "filename": accomp_name,
                    "ext": meta.get("accomp_ext", ".mp3"),
                    "sha256": sha256_file(accomp_path),
                    "size_bytes": int(accomp_path.stat().st_size),
                    "download_path": f"/api/v1/media/jobs/{job_id}/artifacts/{accomp_name}",
                },
                "vgfeat": {
                    "filename": "features.vgfeat",
                    "sha256": sha256_file(vf_path),
                    "size_bytes": int(vf_path.stat().st_size),
                    "download_path": f"/api/v1/media/jobs/{job_id}/artifacts/features.vgfeat",
                },
            }
            if iv_path.is_file():
                artifacts["intervals"] = {
                    "filename": "intervals.json",
                    "sha256": sha256_file(iv_path),
                    "size_bytes": int(iv_path.stat().st_size),
                    "download_path": f"/api/v1/media/jobs/{job_id}/artifacts/intervals.json",
                }
            cv_name = meta.get("clean_vocal_filename")
            if cv_name and (out_dir / cv_name).is_file():
                cv_p = out_dir / cv_name
                artifacts["clean_vocal"] = {
                    "filename": cv_name,
                    "sha256": sha256_file(cv_p),
                    "size_bytes": int(cv_p.stat().st_size),
                    "download_path": f"/api/v1/media/jobs/{job_id}/artifacts/{cv_name}",
                }
            lrc_name = meta.get("lrc_filename")
            if lrc_name and (out_dir / lrc_name).is_file() and (out_dir / lrc_name).stat().st_size > 0:
                lrc_p = out_dir / lrc_name
                artifacts["lrc"] = {
                    "filename": lrc_name,
                    "sha256": sha256_file(lrc_p),
                    "size_bytes": int(lrc_p.stat().st_size),
                    "line_count": int(meta.get("lrc_line_count", 0) or 0),
                    "language": str(meta.get("lrc_language", "") or ""),
                    "download_path": f"/api/v1/media/jobs/{job_id}/artifacts/{lrc_name}",
                }

            self._update_job(
                job_id,
                status="READY_FOR_DOWNLOAD",
                stage_message=f"分离与 .vgfeat 完成（{meta.get('total_elapsed_sec', 0)}s），等待业务后台拉取校验",
                progress_pct=96,
                artifacts=artifacts,
                meta=meta,
                finished_at=int(time.time()),
            )
        except InterruptedError as exc:
            self._update_job(
                job_id,
                status="CANCELLED",
                stage_message="切歌任务已取消",
                error_stage=stage,
                error_message=str(exc),
                finished_at=int(time.time()),
            )
        except Exception as exc:
            # 脱敏：剥离原始预签名及任意重定向 URL 的 query 签名，杜绝泄露到日志/JSON
            msg = str(exc)
            if source_url and source_url in msg:
                msg = msg.replace(source_url, redact_url(source_url))
            msg = redact_urls_in_text(msg)
            cur = self.get_job(job_id) or {}
            prev_tail = redact_urls_in_text(str(cur.get("log_tail") or "").strip())
            combined = f"{prev_tail}\n[ERROR][{stage}] {msg}" if prev_tail else f"[ERROR][{stage}] {msg}"
            self._update_job(
                job_id,
                status="FAILED",
                stage_message=f"阶段 {stage} 失败",
                error_stage=stage,
                error_message=msg[:1000],
                log_tail=combined[-8000:],
                finished_at=int(time.time()),
            )
        finally:
            leftover: Optional[subprocess.Popen] = None
            final_status: Optional[str] = None
            with self._lock:
                cur_j = self._jobs.get(job_id)
                if cur_j is not None:
                    final_status = str(cur_j.get("status") or "")
                if self._active_job_id == job_id:
                    leftover = self._active_proc
                    self._active_job_id = None
                    self._active_job_key = None
                    self._active_proc = None
                    self._cancel_requested = False
            if leftover is not None and leftover.poll() is None:
                terminate_process_tree(leftover)
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:
                    pass
            # 失败或取消时立即回收体积庞大的原曲与 work/ 中间 WAV（仅保留 pipeline.log 供排障）
            if final_status in ("FAILED", "CANCELLED"):
                try:
                    if work_dir.is_dir():
                        shutil.rmtree(work_dir, ignore_errors=True)
                    for src_cand in job_dir.glob("source.*"):
                        src_cand.unlink(missing_ok=True)
                except OSError:
                    pass
