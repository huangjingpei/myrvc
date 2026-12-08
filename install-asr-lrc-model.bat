@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

rem 优先使用仓库内的 .venv，其次兼容整合包自带的 runtime（与 go-compute-agent.bat 保持一致）
set "PYTHON_EXE="
set "PYTHON_FLAGS="
if exist "%SCRIPT_DIR%\.venv\Scripts\python.exe" set "PYTHON_EXE=%SCRIPT_DIR%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%\runtime\python.exe"
    set "PYTHON_FLAGS=-I"
)

if not defined PYTHON_EXE (
    echo [错误] 未找到可用的 Python 环境（.venv 或 runtime）。
    pause
    exit /b 1
)

set "MODEL_NAME=%~1"
if "%MODEL_NAME%"=="" set "MODEL_NAME=large-v3-turbo"

echo ====================================================================
echo VocalGenie 算力机 AI 增强型逐字歌词模型一键安装脚本（CUDA 感知零冲突版）
echo Python : %PYTHON_EXE% %PYTHON_FLAGS%
echo 模型   : %MODEL_NAME%
echo 离线库 : %SCRIPT_DIR%\assets\asr\
echo ====================================================================
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys, platform; print('环境   : Python', sys.version.split()[0], platform.architecture()[0])"
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip --version
echo.

rem 1. 探测现有 PyTorch CUDA 主版本（cu118 -> 11，cu128 -> 12，cpu -> 0）
set "CUDA_MAJOR_TMP=%TEMP%\vg_cuda_major_%RANDOM%.txt"
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import torch; v = str(getattr(torch.version, 'cuda', '') or ''); print(v.split('.')[0] if v else '0')" > "%CUDA_MAJOR_TMP%" 2>nul
set "TORCH_CUDA_MAJOR=0"
if exist "%CUDA_MAJOR_TMP%" (
    set /p TORCH_CUDA_MAJOR=<"%CUDA_MAJOR_TMP%"
    del /q "%CUDA_MAJOR_TMP%" 2>nul
)
echo [CUDA] 检测到 PyTorch CUDA 主版本: %TORCH_CUDA_MAJOR% （cu118 走 PyTorch Whisper GPU；cu12x 走 Faster-Whisper GPU）

rem 2. 自动探测可用 PyPI 镜像源（阿里云 -> 腾讯云 -> 清华 -> PyPI）
set "PIP_MIRROR=%VG_PIP_INDEX_URL%"
if defined PIP_MIRROR goto :mirror_ready
set "MIRROR_TMP=%TEMP%\vg_asr_mirror_%RANDOM%.txt"
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import select_working_pypi_mirror; print(select_working_pypi_mirror('tiktoken'))" > "%MIRROR_TMP%"
if exist "%MIRROR_TMP%" (
    set /p PIP_MIRROR=<"%MIRROR_TMP%"
    del /q "%MIRROR_TMP%" 2>nul
)
:mirror_ready
if "%PIP_MIRROR%"=="" set "PIP_MIRROR=https://mirrors.aliyun.com/pypi/simple"
echo [镜像] 选用 PyPI 源: %PIP_MIRROR%
echo.

if "%TORCH_CUDA_MAJOR%"=="12" goto :branch_cu12

rem ====================================================================
rem 分支 A：CUDA 11.8 (cu118) / CPU 环境 —— 直接复用现有 torch==2.7.1+cu118 GPU 跑 openai-whisper
rem 绝不安装任何 cu12 包，绝不触碰 onnxruntime-gpu 1.18 与 nvidia-*-cu11！
rem ====================================================================
echo [模式] 启用 cu118 零冲突方案：直接复用现有 PyTorch GPU 跑 OpenAI Whisper Turbo（不装任何 CUDA 12 包）

rem 若此前误装过 nvidia-cublas-cu12 / nvidia-cudnn-cu12，自动清理并恢复锁定的 cu11 依赖
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip show nvidia-cublas-cu12 >nul 2>&1
if not errorlevel 1 goto :clean_stray_cu12
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip show nvidia-cudnn-cu12 >nul 2>&1
if not errorlevel 1 goto :clean_stray_cu12
goto :install_openai_whisper

:clean_stray_cu12
echo [清理] 检测到 cu118 环境中存在残留 cu12 包，正在安全卸载并校验恢复 cu11 依赖...
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip uninstall -y nvidia-cublas-cu12 nvidia-cudnn-cu12
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --force-reinstall --no-deps --prefer-binary -i "%PIP_MIRROR%" nvidia-cublas-cu11==11.11.3.6 nvidia-cudnn-cu11==8.9.5.29

:install_openai_whisper
echo.
echo [1/3] 正在安装纯轻量依赖 tiktoken / more-itertools / zhconv 与 openai-whisper (--no-deps，绝不改动 torch/numpy/onnxruntime)...
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --prefer-binary -i "%PIP_MIRROR%" tiktoken more-itertools zhconv
if errorlevel 1 goto :pip_failed
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --no-deps --prefer-binary -i "%PIP_MIRROR%" openai-whisper
if errorlevel 1 goto :pip_failed

echo.
echo [2/3] 正在校验 PyTorch CUDA 11.8 GPU、ONNXRuntime-GPU (cu118 DLL 预加载) 与 openai-whisper 可用性...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.song_separator import preload_venv_cuda_dlls; dirs = preload_venv_cuda_dlls(); import torch, whisper, onnxruntime as ort; print(f'[自检] openai-whisper OK | torch: {torch.__version__} CUDA={torch.cuda.is_available()} | ORT: {ort.__version__} {ort.get_available_providers()} | CUDA DLL dirs={len(dirs)}')"
if errorlevel 1 (
    echo [错误] 依赖导入自检失败，请检查上方报错信息。
    pause
    exit /b 1
)

echo.
echo [3/3] 正在从魔搭 ModelScope 国内高速源预下载 PyTorch 权重 assets\asr\%MODEL_NAME%.pt（支持断点续传）...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import os, pathlib, sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import download_pytorch_whisper_pt; p = download_pytorch_whisper_pt(os.environ['MODEL_NAME'], pathlib.Path('assets/asr')); print('[完成] 离线 PyTorch Whisper 权重已就绪:', p)"
if errorlevel 1 (
    echo [错误] 模型下载失败，请检查网络后重新运行本脚本（支持断点续传）。
    pause
    exit /b 1
)
goto :all_done

rem ====================================================================
rem 分支 B：CUDA 12.x (cu128) 环境 —— 使用 faster-whisper (CTranslate2 CUDA 12 GPU)
rem ====================================================================
:branch_cu12
echo [模式] 启用 cu12x 方案：安装 faster-whisper（--no-deps 保护现有 onnxruntime-gpu）
echo.
echo [1/3] 正在安装 faster-whisper 依赖与 zhconv...
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --prefer-binary -i "%PIP_MIRROR%" "ctranslate2>=4.0,<5" "av>=11" "tokenizers>=0.13,<1" "huggingface_hub>=0.23" tqdm zhconv
if errorlevel 1 goto :pip_failed
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --no-deps --prefer-binary -i "%PIP_MIRROR%" faster-whisper
if errorlevel 1 goto :pip_failed

echo.
echo [2/3] 正在校验 ONNXRuntime-GPU 与 ctranslate2 CUDA 12 可用性...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import ensure_windows_cuda_dll_dirs; ensure_windows_cuda_dll_dirs(); import torch, faster_whisper, ctranslate2, onnxruntime as ort; print(f'[自检] faster-whisper OK | torch: {torch.__version__} CUDA={torch.cuda.is_available()} | ctranslate2 GPUs={ctranslate2.get_cuda_device_count()} | ORT: {ort.get_available_providers()}')"
if errorlevel 1 (
    echo [错误] 依赖导入自检失败，请检查上方报错信息。
    pause
    exit /b 1
)

echo.
echo [3/3] 正在从魔搭 ModelScope 国内高速源预下载 CTranslate2 模型 assets\asr\%MODEL_NAME%（支持断点续传）...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import os, pathlib, sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import download_asr_model_to_dir; p = download_asr_model_to_dir(os.environ['MODEL_NAME'], pathlib.Path('assets/asr') / os.environ['MODEL_NAME']); print('[完成] 离线 Faster-Whisper 模型已就绪:', p)"
if errorlevel 1 (
    echo [错误] 模型下载失败，请检查网络后重新运行本脚本（支持断点续传）。
    pause
    exit /b 1
)
goto :all_done

:pip_failed
echo.
echo [诊断] pip 安装失败，请将以下信息截图发给开发者：
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys, platform; print('Python:', sys.version); print('Arch:', platform.architecture(), platform.machine())"
pause
exit /b 1

:all_done
echo.
echo [成功] AI 增强型逐字歌词识别依赖与离线模型已全部就绪！重启 go-compute-agent.bat 即可自动生效。
pause
