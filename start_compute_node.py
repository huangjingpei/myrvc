#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
myrvc 算力节点统一启动入口（FastAPI Compute Agent + 受控 WebUI 开关）。

示例：
    # 研发调试期（默认开启原 WebUI 7897，同时开启 HMAC 鉴权 API 7898）
    python start_compute_node.py --port 7898 --webui-port 7897 --api-secret <你的强密钥>

    # 后期商用模式（彻底关闭 WebUI 7897，仅保留鉴权 API 7898）
    python start_compute_node.py --port 7898 --disable-webui --api-secret <你的强密钥>
"""
from __future__ import annotations

import argparse
import inspect
import os
import subprocess
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compute_agent.app import create_app
from compute_agent.auth import AgentAuthConfig
from compute_agent.process_guard import is_tcp_port_in_use


def main() -> int:
    parser = argparse.ArgumentParser(description="VocalGenie myrvc Compute Agent Launcher")
    parser.add_argument("--host", default=os.environ.get("VG_AGENT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("VG_AGENT_PORT", "7898")))
    parser.add_argument("--webui-port", type=int, default=int(os.environ.get("VG_WEBUI_PORT", "7897")))
    parser.add_argument("--pycmd", default=sys.executable, help="用于拉起训练和 WebUI 子进程的 Python 路径")
    parser.add_argument("--api-key-id", default=os.environ.get("VG_AGENT_KEY_ID", "vocalgenie-admin"))
    parser.add_argument("--api-secret", default=os.environ.get("VG_AGENT_API_SECRET", ""))
    parser.add_argument("--allow-ips", default=os.environ.get("VG_AGENT_ALLOW_IPS", ""))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--enable-webui", action="store_true", help="显式开启原有 Gradio WebUI")
    group.add_argument("--disable-webui", action="store_true", help="显式关闭原有 Gradio WebUI（商用推荐）")
    args = parser.parse_args()

    if not args.api_secret:
        print(
            "[ERROR] 必须通过 --api-secret 或环境变量 VG_AGENT_API_SECRET 配置 HMAC 鉴权密钥！",
            file=sys.stderr,
        )
        return 1

    if is_tcp_port_in_use(args.host, args.port):
        print(
            f"[ERROR] 端口 {args.host}:{args.port} 已被占用，无法重复启动 Compute Agent。\n"
            f"        请检查是否已有另一个 go-compute-agent.bat 窗口在运行，或执行：\n"
            f"        netstat -ano | findstr :{args.port}",
            file=sys.stderr,
        )
        return 1

    allow_ips = {ip.strip() for ip in args.allow_ips.split(",") if ip.strip()}
    auth_cfg = AgentAuthConfig(
        key_id=args.api_key_id,
        api_secret=args.api_secret,
        allow_ips=allow_ips,
    )

    default_webui = True
    if args.disable_webui:
        default_webui = False
    elif args.enable_webui:
        default_webui = True
    elif os.environ.get("VG_ENABLE_WEBUI", "").strip().lower() in ("0", "false", "no"):
        default_webui = False

    app = create_app(
        repo_root=REPO_ROOT,
        python_exe=args.pycmd,
        auth_config=auth_cfg,
        webui_port=args.webui_port,
        default_enable_webui=default_webui,
    )
    if args.disable_webui:
        app.state.webui_manager.set_enabled(False, apply_now=False)
    elif args.enable_webui:
        app.state.webui_manager.set_enabled(True, apply_now=False)

    try:
        probe = subprocess.run(
            [args.pycmd, "-c", "import onnx, onnxruntime"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
        if probe.returncode != 0:
            print(
                "[WARN] 检测到当前 Python 环境缺少或无法加载 onnx / onnxruntime，训练任务将在开始前提前失败。\n"
                f'       请先执行："{args.pycmd}" -m pip install "onnx==1.17.0" "numpy>=1.26.4,<2"',
                file=sys.stderr,
            )
    except Exception as exc:
        print(f"[WARN] 启动预检 onnx/onnxruntime 跳过：{exc}", file=sys.stderr)

    try:
        from compute_agent.media_runner import check_media_models_status

        ms = check_media_models_status(REPO_ROOT)
        if not ms["ready"]:
            missing = ms["missing_separation"] + ms["missing_vgfeat"]
            print(
                f"[WARN] 歌曲分离/.vgfeat 模型尚未放齐（不影响音色训练）：{', '.join(missing[:6])}\n"
                "       请将 4 个 MDX ONNX 放入 assets/separation/，将 content_encoder.onnx + pitch_estimator.onnx 放入 assets/vgfeat/",
                file=sys.stderr,
            )
        else:
            print(f"[ComputeAgent] Media lane models ready (vgfeat_backend={ms['vgfeat_backend']})")
    except Exception as exc:
        print(f"[WARN] 启动预检切歌模型跳过：{exc}", file=sys.stderr)

    print(
        f"[ComputeAgent] Starting on http://{args.host}:{args.port} | "
        f"key_id={args.api_key_id} | enable_webui={app.state.webui_manager.enabled} (port {args.webui_port})"
    )
    run_kwargs = {
        "host": args.host,
        "port": args.port,
        "log_level": "info",
        "timeout_keep_alive": 30,
    }
    if "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config.__init__).parameters:
        run_kwargs["timeout_graceful_shutdown"] = 10
    uvicorn.run(app, **run_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
