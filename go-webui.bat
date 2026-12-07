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
    echo 请先在当前目录创建虚拟环境并安装依赖：
    echo     py -3.12 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirments_cu118_py312.txt
    pause
    exit /b 1
)

set "PATH=%SCRIPT_DIR%\.venv\Scripts;%SCRIPT_DIR%\runtime;%PATH%"
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_PROXY=localhost,127.0.0.1,::1,%NO_PROXY%"
echo 首次启动程序可能需要耐心等待20秒
"%PYTHON_EXE%" %PYTHON_FLAGS% webui.py --pycmd "%PYTHON_EXE%" --port 7897
pause
