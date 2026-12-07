@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

rem 优先使用仓库内的 .venv，其次兼容整合包自带的 runtime
set "PYTHON_EXE="
set "PYTHON_FLAGS="
if exist "%SCRIPT_DIR%\.venv\Scripts\python.exe" set "PYTHON_EXE=%SCRIPT_DIR%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%\runtime\python.exe"
    set "PYTHON_FLAGS=-I"
)

if not defined PYTHON_EXE (
    echo 未找到可用的 Python 环境。
    pause
    exit /b 1
)

if "%VG_AGENT_API_SECRET%"=="" (
    echo [提示] 请先设置环境变量 VG_AGENT_API_SECRET（需与管理后台「算力机器配置」中的 HMAC 密钥一致）
    echo 例如：set VG_AGENT_API_SECRET=你的32位以上随机密钥
    pause
    exit /b 1
)

set "PATH=%SCRIPT_DIR%\.venv\Scripts;%SCRIPT_DIR%\runtime;%PATH%"
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_PROXY=localhost,127.0.0.1,::1,%NO_PROXY%"
"%PYTHON_EXE%" %PYTHON_FLAGS% start_compute_node.py --pycmd "%PYTHON_EXE%" %*
pause
