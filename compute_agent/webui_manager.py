# -*- coding: utf-8 -*-
"""Lifecycle manager for the legacy Gradio WebUI subprocess (enable_webui switch)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from compute_agent.process_guard import (
    assign_child_to_kill_on_close,
    is_pid_running,
    kill_stale_managed_webui_pid,
)


def terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class WebUiProcessManager:
    """
    Manages the legacy `webui.py` Gradio process behind an explicit `enable_webui` switch.
    State is persisted to `agent_state.json` so commercial deployments stay locked down across restarts.
    """

    def __init__(
        self,
        repo_root: Path,
        python_exe: str,
        webui_port: int = 7897,
        default_enabled: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.python_exe = python_exe
        self.webui_port = int(webui_port)
        self.state_file = self.repo_root / "agent_state.json"
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._enabled = self._load_persisted_enabled(default_enabled)

    def _load_persisted_enabled(self, default_enabled: bool) -> bool:
        if self.state_file.is_file():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if "enable_webui" in data:
                    return bool(data["enable_webui"])
            except Exception:
                pass
        return bool(default_enabled)

    def _persist_state(
        self,
        webui_pid: Optional[int] = None,
        preserve_pids: bool = False,
    ) -> None:
        data: Dict[str, Any] = {}
        if self.state_file.is_file():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data["enable_webui"] = self._enabled
        data["webui_port"] = self.webui_port
        if not preserve_pids:
            data["agent_pid"] = os.getpid() if webui_pid else None
            data["webui_pid"] = int(webui_pid) if webui_pid else None
        self.state_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load_recorded_pids(self) -> Tuple[Optional[int], Optional[int]]:
        if not self.state_file.is_file():
            return None, None
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            raw_agent = data.get("agent_pid")
            raw_webui = data.get("webui_pid")
            return (
                int(raw_agent) if raw_agent else None,
                int(raw_webui) if raw_webui else None,
            )
        except Exception:
            return None, None

    def _cleanup_stale_recorded_webui_locked(self) -> None:
        recorded_agent_pid, recorded_webui_pid = self._load_recorded_pids()
        if not recorded_webui_pid:
            return
        if (
            recorded_agent_pid
            and recorded_agent_pid != os.getpid()
            and is_pid_running(recorded_agent_pid)
        ):
            print(
                f"[WARN] agent_state.json 中的 webui_pid={recorded_webui_pid} 归属于仍在运行的"
                f" ComputeAgent(pid={recorded_agent_pid})，跳过自动清理。",
                file=sys.stderr,
            )
            return
        kill_stale_managed_webui_pid(recorded_webui_pid, self.webui_port)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def ensure_synced(self) -> bool:
        with self._lock:
            if self._enabled:
                self._start_locked()
            else:
                self._stop_locked()
            return self._proc is not None and self._proc.poll() is None

    def set_enabled(self, enable: bool, apply_now: bool = True) -> Dict[str, Any]:
        with self._lock:
            self._enabled = bool(enable)
            cur_pid = self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None
            self._persist_state(cur_pid, preserve_pids=not apply_now and cur_pid is None)
            if apply_now:
                if self._enabled:
                    self._start_locked()
                else:
                    self._stop_locked()
            return {
                "enable_webui": self._enabled,
                "webui_running": self._proc is not None and self._proc.poll() is None,
                "webui_port": self.webui_port,
            }

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        # 若上次旧版进程非正常退出残留了受控 webui.py PID，先安全校验命令行且确认旧父进程已退出后再清理，避免 7897 端口冲突
        self._cleanup_stale_recorded_webui_locked()
        webui_script = self.repo_root / "webui.py"
        if not webui_script.is_file():
            return
        env = os.environ.copy()
        env.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
        # 受 Compute Agent 托管时严格绑定指定 WebUI 端口，禁止自动 +1 顺延抢占 7898 API 端口
        env["VG_WEBUI_STRICT_PORT"] = "1"
        cmd = [
            self.python_exe,
            str(webui_script),
            "--pycmd",
            self.python_exe,
            "--port",
            str(self.webui_port),
            "--noautoopen",
        ]
        kwargs: Dict[str, Any] = {
            "cwd": str(self.repo_root),
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(cmd, **kwargs)
        assign_child_to_kill_on_close(self._proc)
        self._persist_state(self._proc.pid)

    def _stop_locked(self) -> None:
        if self._proc is not None:
            terminate_process_tree(self._proc)
            self._proc = None
        self._cleanup_stale_recorded_webui_locked()
        if self.repo_root.is_dir():
            try:
                self._persist_state(None)
            except OSError:
                pass

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()
