# -*- coding: utf-8 -*-
"""
FastAPI Compute Agent for myrvc (compatible with FastAPI 0.88~0.139 & Pydantic v1/v2).
Provides HMAC-authenticated training orchestration, FP32 ONNX export, artifact download,
WebUI lifecycle switch, and disk cache cleanup APIs.
"""
from __future__ import annotations

import atexit
import base64
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".webm",
}
MAX_JOB_SPEC_HEADER_LEN = 65536

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from compute_agent.auth import AgentAuthConfig, HmacVerifier
from compute_agent.cache_cleaner import (
    CacheCleaner,
    validate_managed_exp_name,
    validate_managed_media_key,
    validate_managed_synth_key,
)
from compute_agent.job_runner import TrainingJobRunner, query_gpu_info
from compute_agent.media_runner import MediaJobRunner, check_media_models_status, validate_safe_source_url
from compute_agent.process_guard import install_console_ctrl_cleanup
from compute_agent.seedvc_engine import check_seedvc_models_status
from compute_agent.seedvc_runner import SeedVcJobRunner
from compute_agent.webui_manager import WebUiProcessManager


class WebUiToggleReq(BaseModel):
    enable: bool


class CacheCleanupReq(BaseModel):
    mode: str = "job"  # "job" | "media_job" | "all_idle"
    exp_name: Optional[str] = None
    job_key: Optional[str] = None
    keep_exp_names: Optional[List[str]] = None
    remove_weights: bool = True
    remove_exports: bool = True
    clean_temp: bool = True
    temp_max_age_sec: int = 3600


def create_app(
    repo_root: Optional[Path] = None,
    python_exe: Optional[str] = None,
    auth_config: Optional[AgentAuthConfig] = None,
    webui_port: int = 7897,
    default_enable_webui: bool = True,
) -> FastAPI:
    root = Path(repo_root or Path(__file__).resolve().parent.parent).resolve()
    py_exe = python_exe or sys.executable
    verifier = HmacVerifier(auth_config or AgentAuthConfig.from_env())
    webui_mgr = WebUiProcessManager(
        repo_root=root,
        python_exe=py_exe,
        webui_port=webui_port,
        default_enabled=default_enable_webui,
    )
    runner = TrainingJobRunner(repo_root=root, python_exe=py_exe)
    media_runner = MediaJobRunner(repo_root=root, python_exe=py_exe, training_busy_fn=runner.is_busy)
    synth_runner = SeedVcJobRunner(repo_root=root, python_exe=py_exe, training_busy_fn=runner.is_busy)
    cleaner = CacheCleaner(repo_root=root)

    app = FastAPI(title="VocalGenie myrvc Compute Agent", version="1.2.0")
    app.state.webui_manager = webui_mgr
    app.state.job_runner = runner
    app.state.media_runner = media_runner
    app.state.synth_runner = synth_runner
    app.state.cache_cleaner = cleaner

    async def auth_json(request: Request) -> None:
        await verifier.verify(request, stream_body=False)

    async def auth_stream(request: Request) -> None:
        await verifier.verify(request, stream_body=True)

    @app.on_event("startup")
    def _on_startup() -> None:
        if os.environ.get("VG_AGENT_SKIP_WEBUI_AUTOSTART") != "1":
            webui_mgr.ensure_synced()

    def _cleanup_all_children() -> None:
        synth_runner.shutdown()
        media_runner.shutdown()
        runner.shutdown()
        webui_mgr.shutdown()

    atexit.register(_cleanup_all_children)
    install_console_ctrl_cleanup(_cleanup_all_children)

    @app.on_event("shutdown")
    def _on_shutdown() -> None:
        _cleanup_all_children()

    @app.get("/api/v1/health", dependencies=[Depends(auth_json)])
    def health() -> Dict[str, Any]:
        active_exps = runner.active_exp_names()
        active_media = media_runner.active_job_keys()
        active_synth = synth_runner.active_job_keys()
        disk = cleaner.get_disk_and_cache_stats(
            active_exp_names=active_exps,
            active_media_keys=active_media,
            active_synth_keys=active_synth,
        )
        m_models = check_media_models_status(root)
        s_models = check_seedvc_models_status(root)
        ft_cache_dir = root / "assets" / "seedvc_ft_cache"
        cached_ft_shas: List[str] = []
        if ft_cache_dir.is_dir():
            for p in ft_cache_dir.glob("*.pth"):
                stem = p.stem.lower()
                if len(stem) == 64 and p.stat().st_size > 1024:
                    cached_ft_shas.append(stem)
        return {
            "status": "BUSY" if runner.is_busy() else "ONLINE",
            "active_job_id": runner.active_job_id(),
            "active_exp_names": sorted(active_exps),
            "media_status": "BUSY" if media_runner.is_busy() else "IDLE",
            "active_media_job_id": media_runner.active_job_id(),
            "active_media_keys": sorted(active_media),
            "media_models": m_models,
            "media_models_ready": m_models["ready"],
            "synth_status": "BUSY" if synth_runner.is_busy() else "IDLE",
            "active_synth_job_id": synth_runner.active_job_id(),
            "active_synth_keys": sorted(active_synth),
            "seedvc_models": s_models,
            "seedvc_ready": s_models["ready"],
            "cached_ft_sha256s": sorted(cached_ft_shas),
            "enable_webui": webui_mgr.enabled,
            "webui_running": webui_mgr.is_running(),
            "webui_port": webui_mgr.webui_port,
            "gpus": query_gpu_info(),
            "disk_total_bytes": disk["disk_total_bytes"],
            "disk_free_bytes": disk["disk_free_bytes"],
            "cache_size_bytes": disk["cache_size_bytes"],
            "cache_breakdown": disk["breakdown"],
        }

    @app.post("/api/v1/system/webui", dependencies=[Depends(auth_json)])
    def toggle_webui(req: WebUiToggleReq) -> Dict[str, Any]:
        return webui_mgr.set_enabled(req.enable)

    @app.post("/api/v1/jobs/train", dependencies=[Depends(auth_stream)])
    async def start_train_job(request: Request) -> Dict[str, Any]:
        raw_spec_b64 = (request.headers.get("X-VG-Job-Spec") or "").strip()
        if not raw_spec_b64:
            raise HTTPException(status_code=400, detail="Missing X-VG-Job-Spec header")
        if len(raw_spec_b64) > MAX_JOB_SPEC_HEADER_LEN:
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec header too large")
        try:
            spec = json.loads(base64.b64decode(raw_spec_b64).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid X-VG-Job-Spec header: {exc}")
        if not isinstance(spec, dict):
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec must decode to a JSON object")

        try:
            exp_name = validate_managed_exp_name(spec.get("exp_name", ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if runner.is_busy():
            raise HTTPException(status_code=409, detail=f"Compute node is BUSY (active_job_id={runner.active_job_id()})")

        raw_fname = spec.get("filename") or request.headers.get("X-VG-Filename") or "sample.wav"
        orig_name = str(raw_fname).replace("\\", "/").rsplit("/", 1)[-1]
        ext = os.path.splitext(orig_name)[1].lower() or ".wav"
        if ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported audio file extension: {ext}")

        # 磁盘最低可用空间预检，避免训练/导出写满磁盘拖垮算力机（默认 5 GB）
        min_free_gb = max(0.0, float(os.environ.get("VG_AGENT_MIN_FREE_GB", "5")))
        if min_free_gb > 0:
            free_bytes = shutil.disk_usage(str(root)).free
            if free_bytes < int(min_free_gb * 1024 * 1024 * 1024):
                raise HTTPException(
                    status_code=507,
                    detail=f"Insufficient disk space: free={free_bytes // (1024 * 1024)} MB < required={int(min_free_gb * 1024)} MB",
                )

        upload_dir = root / "logs" / exp_name / "uploaded_audio"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / f"source{ext}"
        max_upload_mb = max(10, int(os.environ.get("VG_AGENT_MAX_UPLOAD_MB", "500")))
        max_upload_bytes = max_upload_mb * 1024 * 1024

        def _cleanup_upload() -> None:
            try:
                dest_path.unlink(missing_ok=True)
                if upload_dir.is_dir() and not any(upload_dir.iterdir()):
                    upload_dir.rmdir()
            except OSError:
                pass

        written = 0
        try:
            with dest_path.open("wb") as out:
                async for chunk in request.stream():
                    if chunk:
                        written += len(chunk)
                        if written > max_upload_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Sample audio exceeds limit ({max_upload_mb} MB)",
                            )
                        out.write(chunk)
        except BaseException:
            _cleanup_upload()
            raise
        if written == 0:
            _cleanup_upload()
            raise HTTPException(status_code=400, detail="Empty sample audio body")

        try:
            job = runner.submit_job(
                exp_name=exp_name,
                voice_model_id=int(spec.get("voice_model_id", 0)),
                user_id=int(spec.get("user_id", 0)),
                sample_audio_path=dest_path,
                train_config=spec.get("train_config") or {},
                onnx_config=spec.get("onnx_config") or {},
            )
            return job
        except RuntimeError as exc:
            _cleanup_upload()
            if str(exc).startswith("BUSY:"):
                raise HTTPException(status_code=409, detail=str(exc))
            raise HTTPException(status_code=500, detail=str(exc))
        except Exception as exc:
            _cleanup_upload()
            raise HTTPException(status_code=400, detail=f"Invalid job submission: {exc}")

    @app.get("/api/v1/jobs/{remote_job_id}", dependencies=[Depends(auth_json)])
    def get_job_status(remote_job_id: str) -> Dict[str, Any]:
        job = runner.get_job(remote_job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {remote_job_id}")
        return job

    @app.post("/api/v1/jobs/{remote_job_id}/cancel", dependencies=[Depends(auth_json)])
    def cancel_job(remote_job_id: str) -> Dict[str, Any]:
        try:
            return runner.cancel_job(remote_job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Job not found: {remote_job_id}")

    @app.get("/api/v1/jobs/{remote_job_id}/artifacts/{filename}", dependencies=[Depends(auth_stream)])
    def download_artifact(remote_job_id: str, filename: str) -> FileResponse:
        path = runner.get_artifact_path(remote_job_id, filename)
        if not path:
            raise HTTPException(status_code=404, detail=f"Artifact not available: {filename}")
        media_type = "application/json" if filename.endswith(".json") else "application/octet-stream"
        return FileResponse(path=str(path), filename=filename, media_type=media_type)

    @app.post("/api/v1/media/jobs", dependencies=[Depends(auth_stream)])
    async def start_media_job(request: Request) -> Dict[str, Any]:
        raw_spec_b64 = (request.headers.get("X-VG-Job-Spec") or "").strip()
        if not raw_spec_b64:
            raise HTTPException(status_code=400, detail="Missing X-VG-Job-Spec header")
        if len(raw_spec_b64) > MAX_JOB_SPEC_HEADER_LEN:
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec header too large")
        try:
            spec = json.loads(base64.b64decode(raw_spec_b64).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid X-VG-Job-Spec header: {exc}")
        if not isinstance(spec, dict):
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec must decode to a JSON object")

        try:
            job_key = validate_managed_media_key(spec.get("job_key", ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        allow_overlap = bool(spec.get("allow_overlap", True))
        if media_runner.is_busy():
            raise HTTPException(status_code=409, detail=f"Media lane is BUSY (active={media_runner.active_job_id()})")
        if not allow_overlap and runner.is_busy():
            raise HTTPException(status_code=409, detail="Training lane is BUSY and allow_overlap=false")

        raw_fname = spec.get("filename") or request.headers.get("X-VG-Filename") or "source.mp3"
        orig_name = str(raw_fname).replace("\\", "/").rsplit("/", 1)[-1]
        ext = os.path.splitext(orig_name)[1].lower() or ".mp3"
        if ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported audio file extension: {ext}")

        source_url = str(spec.get("source_url") or "").strip() or None
        if source_url:
            try:
                validate_safe_source_url(source_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        min_free_gb = max(0.0, float(os.environ.get("VG_AGENT_MIN_FREE_GB", "5")))
        if min_free_gb > 0:
            free_bytes = shutil.disk_usage(str(root)).free
            if free_bytes < int(min_free_gb * 1024 * 1024 * 1024):
                raise HTTPException(
                    status_code=507,
                    detail=f"Insufficient disk space: free={free_bytes // (1024 * 1024)} MB < required={int(min_free_gb * 1024)} MB",
                )

        local_src: Optional[Path] = None
        job_dir = root / "media_jobs" / job_key

        def _cleanup_media_upload() -> None:
            try:
                if local_src is not None:
                    local_src.unlink(missing_ok=True)
                if job_dir.is_dir() and not any(job_dir.iterdir()):
                    job_dir.rmdir()
            except OSError:
                pass

        if not source_url:
            job_dir.mkdir(parents=True, exist_ok=True)
            local_src = job_dir / f"source{ext}"
            max_song_mb = max(10, int(os.environ.get("VG_AGENT_MAX_SONG_MB", "150")))
            max_song_bytes = max_song_mb * 1024 * 1024
            written = 0
            try:
                with local_src.open("wb") as out:
                    async for chunk in request.stream():
                        if chunk:
                            written += len(chunk)
                            if written > max_song_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail=f"Source audio exceeds limit ({max_song_mb} MB)",
                                )
                            out.write(chunk)
            except BaseException:
                _cleanup_media_upload()
                raise
            if written == 0:
                _cleanup_media_upload()
                raise HTTPException(status_code=400, detail="Empty source audio body and no source_url provided")

        try:
            return media_runner.submit_job(
                job_key=job_key,
                master_song_id=int(spec.get("master_song_id", 0)),
                separation_config=spec.get("separation_config") or {},
                local_source_path=local_src,
                source_url=source_url,
                source_ext=ext,
                allow_overlap=allow_overlap,
            )
        except RuntimeError as exc:
            _cleanup_media_upload()
            if str(exc).startswith("BUSY:"):
                raise HTTPException(status_code=409, detail=str(exc))
            raise HTTPException(status_code=500, detail=str(exc))
        except Exception as exc:
            _cleanup_media_upload()
            raise HTTPException(status_code=400, detail=f"Invalid media job submission: {exc}")

    @app.get("/api/v1/media/jobs/{remote_job_id}", dependencies=[Depends(auth_json)])
    def get_media_job_status(remote_job_id: str) -> Dict[str, Any]:
        job = media_runner.get_job(remote_job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Media job not found: {remote_job_id}")
        return job

    @app.post("/api/v1/media/jobs/{remote_job_id}/cancel", dependencies=[Depends(auth_json)])
    def cancel_media_job(remote_job_id: str) -> Dict[str, Any]:
        try:
            return media_runner.cancel_job(remote_job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Media job not found: {remote_job_id}")

    @app.get("/api/v1/media/jobs/{remote_job_id}/artifacts/{filename}", dependencies=[Depends(auth_stream)])
    def download_media_artifact(remote_job_id: str, filename: str) -> FileResponse:
        path = media_runner.get_artifact_path(remote_job_id, filename)
        if not path:
            raise HTTPException(status_code=404, detail=f"Media artifact not available: {filename}")
        if filename.endswith(".json"):
            media_type = "application/json"
        elif filename.endswith(".lrc"):
            media_type = "text/plain; charset=utf-8"
        elif filename.endswith(".mp3"):
            media_type = "audio/mpeg"
        elif filename.endswith(".wav"):
            media_type = "audio/wav"
        else:
            media_type = "application/octet-stream"
        return FileResponse(path=str(path), filename=filename, media_type=media_type)

    # ==================== Seed-VC 云端离线合成车道 ====================

    @app.post("/api/v1/synth/jobs", dependencies=[Depends(auth_stream)])
    async def start_synth_job(request: Request) -> Dict[str, Any]:
        raw_spec_b64 = (request.headers.get("X-VG-Job-Spec") or "").strip()
        if not raw_spec_b64:
            raise HTTPException(status_code=400, detail="Missing X-VG-Job-Spec header")
        if len(raw_spec_b64) > MAX_JOB_SPEC_HEADER_LEN:
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec header too large")
        try:
            spec = json.loads(base64.b64decode(raw_spec_b64).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid X-VG-Job-Spec header: {exc}")
        if not isinstance(spec, dict):
            raise HTTPException(status_code=400, detail="X-VG-Job-Spec must decode to a JSON object")

        try:
            job_key = validate_managed_synth_key(spec.get("job_key", ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        allow_overlap = bool(spec.get("allow_overlap", True))
        if synth_runner.is_busy():
            raise HTTPException(status_code=409, detail=f"Synth lane is BUSY (active={synth_runner.active_job_id()})")
        if not allow_overlap and runner.is_busy():
            raise HTTPException(status_code=409, detail="Training lane is BUSY and allow_overlap=false")

        dry_url = str(spec.get("dry_vocal_url") or "").strip() or None
        ref_url = str(spec.get("ref_vocal_url") or "").strip() or None
        ft_url = str(spec.get("ft_ckpt_url") or "").strip() or None
        ft_sha = str(spec.get("ft_ckpt_sha256") or "").strip().lower() or None
        for u in (dry_url, ref_url, ft_url):
            if u:
                try:
                    validate_safe_source_url(u)
                except (ValueError, RuntimeError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc))

        min_free_gb = max(0.0, float(os.environ.get("VG_AGENT_MIN_FREE_GB", "5")))
        if min_free_gb > 0:
            free_bytes = shutil.disk_usage(str(root)).free
            if free_bytes < int(min_free_gb * 1024 * 1024 * 1024):
                raise HTTPException(
                    status_code=507,
                    detail=f"Insufficient disk space: free={free_bytes // (1024 * 1024)} MB < required={int(min_free_gb * 1024)} MB",
                )

        job_dir = root / "synth_jobs" / job_key
        job_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = job_dir / "inputs.zip"
        local_dry: Optional[Path] = None
        local_ref: Optional[Path] = None
        local_ft: Optional[Path] = None

        def _cleanup_synth_upload() -> None:
            try:
                if job_dir.is_dir():
                    shutil.rmtree(job_dir, ignore_errors=True)
            except OSError:
                pass

        max_bundle_mb = max(50, int(os.environ.get("VG_AGENT_MAX_SYNTH_BUNDLE_MB", "800")))
        max_bundle_bytes = max_bundle_mb * 1024 * 1024
        written = 0
        try:
            with bundle_path.open("wb") as out:
                async for chunk in request.stream():
                    if chunk:
                        written += len(chunk)
                        if written > max_bundle_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Synth input bundle exceeds limit ({max_bundle_mb} MB)",
                            )
                        out.write(chunk)
            if written > 0:
                with zipfile.ZipFile(bundle_path, "r") as zf:
                    total_unpacked = 0
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        fname = Path(info.filename).name
                        if not fname or fname != info.filename or ".." in info.filename:
                            raise HTTPException(status_code=400, detail=f"Invalid zip entry: {info.filename}")
                        total_unpacked += info.file_size
                        if total_unpacked > max_bundle_bytes * 2:
                            raise HTTPException(status_code=413, detail="Unpacked synth bundle exceeds limit")
                        ext = os.path.splitext(fname)[1].lower()
                        lower = fname.lower()
                        if lower.startswith("dry_vocal") and ext in ALLOWED_AUDIO_EXTS:
                            dest = job_dir / f"dry_vocal{ext}"
                            with zf.open(info, "r") as src_f, dest.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                            local_dry = dest
                        elif lower.startswith("ref_vocal") and ext in ALLOWED_AUDIO_EXTS:
                            dest = job_dir / f"ref_vocal{ext}"
                            with zf.open(info, "r") as src_f, dest.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                            local_ref = dest
                        elif lower.startswith("ft_ckpt") and ext in (".pth", ".pt"):
                            dest = job_dir / f"ft_ckpt{ext}"
                            with zf.open(info, "r") as src_f, dest.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                            local_ft = dest
                            # 顺手写入算力机本地 SHA-256 缓存，后续该用户所有歌曲直接免上传命中
                            try:
                                from compute_agent.job_runner import sha256_file as _sha256_file
                                actual_sha = _sha256_file(dest)
                                cache_dir = root / "assets" / "seedvc_ft_cache"
                                cache_dir.mkdir(parents=True, exist_ok=True)
                                cache_path = cache_dir / f"{actual_sha}.pth"
                                if not cache_path.is_file():
                                    tmp_c = cache_dir / f"{actual_sha}.pth.tmp"
                                    shutil.copy2(dest, tmp_c)
                                    tmp_c.replace(cache_path)
                            except Exception:
                                pass
                bundle_path.unlink(missing_ok=True)
            else:
                bundle_path.unlink(missing_ok=True)
        except ClientDisconnect:
            _cleanup_synth_upload()
            print(f"[WARN][Synth] Client disconnected while uploading bundle for {job_key} ({written // (1024 * 1024)} MB received)", file=sys.stderr, flush=True)
            raise HTTPException(status_code=499, detail="Client disconnected during upload")
        except BaseException:
            _cleanup_synth_upload()
            raise

        if local_dry is None and not dry_url:
            _cleanup_synth_upload()
            raise HTTPException(status_code=400, detail="Missing dry_vocal input in zip bundle or dry_vocal_url")
        if local_ref is None and not ref_url:
            _cleanup_synth_upload()
            raise HTTPException(status_code=400, detail="Missing ref_vocal input in zip bundle or ref_vocal_url")

        dry_ext = os.path.splitext(str(spec.get("dry_filename") or "dry.mp3"))[1].lower() or ".mp3"
        ref_ext = os.path.splitext(str(spec.get("ref_filename") or "ref.wav"))[1].lower() or ".wav"
        if dry_ext not in ALLOWED_AUDIO_EXTS:
            dry_ext = ".mp3"
        if ref_ext not in ALLOWED_AUDIO_EXTS:
            ref_ext = ".wav"

        try:
            return synth_runner.submit_job(
                job_key=job_key,
                user_id=int(spec.get("user_id", 0)),
                master_song_id=int(spec.get("master_song_id", 0)),
                voice_model_id=int(spec.get("voice_model_id", 0)),
                synthesis_config=spec.get("synthesis_config") or {},
                local_dry_path=local_dry,
                local_ref_path=local_ref,
                local_ft_ckpt_path=local_ft,
                dry_vocal_url=dry_url,
                ref_vocal_url=ref_url,
                ft_ckpt_url=ft_url,
                ft_ckpt_sha256=ft_sha,
                dry_ext=dry_ext,
                ref_ext=ref_ext,
                allow_overlap=allow_overlap,
            )
        except RuntimeError as exc:
            _cleanup_synth_upload()
            if str(exc).startswith("BUSY:"):
                raise HTTPException(status_code=409, detail=str(exc))
            raise HTTPException(status_code=500, detail=str(exc))
        except Exception as exc:
            _cleanup_synth_upload()
            raise HTTPException(status_code=400, detail=f"Invalid synth job submission: {exc}")

    @app.get("/api/v1/synth/jobs/{remote_job_id}", dependencies=[Depends(auth_json)])
    def get_synth_job_status(remote_job_id: str) -> Dict[str, Any]:
        job = synth_runner.get_job(remote_job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Synth job not found: {remote_job_id}")
        return job

    @app.post("/api/v1/synth/jobs/{remote_job_id}/cancel", dependencies=[Depends(auth_json)])
    def cancel_synth_job(remote_job_id: str) -> Dict[str, Any]:
        try:
            return synth_runner.cancel_job(remote_job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Synth job not found: {remote_job_id}")

    @app.get("/api/v1/synth/jobs/{remote_job_id}/artifacts/{filename}", dependencies=[Depends(auth_stream)])
    def download_synth_artifact(remote_job_id: str, filename: str) -> FileResponse:
        path = synth_runner.get_artifact_path(remote_job_id, filename)
        if not path:
            raise HTTPException(status_code=404, detail=f"Synth artifact not available: {filename}")
        if filename.endswith(".json"):
            media_type = "application/json"
        elif filename.endswith(".mp3"):
            media_type = "audio/mpeg"
        elif filename.endswith(".wav"):
            media_type = "audio/wav"
        else:
            media_type = "application/octet-stream"
        return FileResponse(path=str(path), filename=filename, media_type=media_type)

    @app.get("/api/v1/cache/stats", dependencies=[Depends(auth_json)])
    def cache_stats() -> Dict[str, Any]:
        return cleaner.get_disk_and_cache_stats(
            active_exp_names=runner.active_exp_names(),
            active_media_keys=media_runner.active_job_keys(),
            active_synth_keys=synth_runner.active_job_keys(),
        )

    @app.post("/api/v1/cache/cleanup", dependencies=[Depends(auth_json)])
    def cache_cleanup(req: CacheCleanupReq) -> Dict[str, Any]:
        active = runner.active_exp_names()
        active_media = media_runner.active_job_keys()
        active_synth = synth_runner.active_job_keys()
        mode = (req.mode or "job").strip().lower()
        try:
            if mode == "job":
                if not req.exp_name:
                    raise HTTPException(status_code=400, detail="exp_name is required for mode=job")
                return cleaner.cleanup_job(
                    exp_name=req.exp_name,
                    active_exp_names=active,
                    remove_weights=req.remove_weights,
                    remove_exports=req.remove_exports,
                    clean_temp=req.clean_temp,
                    temp_max_age_sec=req.temp_max_age_sec,
                )
            if mode == "media_job":
                target_key = req.job_key or req.exp_name
                if not target_key:
                    raise HTTPException(status_code=400, detail="job_key is required for mode=media_job")
                return cleaner.cleanup_media_job(
                    job_key=target_key,
                    active_media_keys=active_media,
                )
            if mode == "synth_job":
                target_key = req.job_key or req.exp_name
                if not target_key:
                    raise HTTPException(status_code=400, detail="job_key is required for mode=synth_job")
                return cleaner.cleanup_synth_job(
                    job_key=target_key,
                    active_synth_keys=active_synth,
                )
            if mode == "all_idle":
                return cleaner.cleanup_all_idle(
                    active_exp_names=active,
                    active_media_keys=active_media,
                    active_synth_keys=active_synth,
                    keep_exp_names=req.keep_exp_names,
                    remove_weights=req.remove_weights,
                    remove_exports=req.remove_exports,
                    clean_temp=req.clean_temp,
                    temp_max_age_sec=req.temp_max_age_sec,
                )
            raise HTTPException(status_code=400, detail=f"Unsupported cleanup mode: {mode}")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    return app
