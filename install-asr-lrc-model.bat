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
if "%HF_ENDPOINT%"=="" set "HF_ENDPOINT=https://hf-mirror.com"

echo ====================================================================
echo VocalGenie 算力机 AI 自动歌词识别模型一键安装脚本（GPU 依赖保护版）
echo Python : %PYTHON_EXE% %PYTHON_FLAGS%
echo 模型   : %MODEL_NAME%
echo 镜像   : %HF_ENDPOINT%
echo 目标   : %SCRIPT_DIR%\assets\asr\%MODEL_NAME%
echo ====================================================================
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys, platform; print('环境   : Python', sys.version.split()[0], platform.architecture()[0])"
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip --version
echo.

rem 校验 Python 为 64 位且 >= 3.8（ctranslate2 仅提供 64 位 Python >= 3.8 预编译轮子）
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys, struct; ok = (struct.calcsize('P')*8 == 64) and (sys.version_info >= (3, 8)); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo [错误] 当前 Python 为 32 位或版本低于 3.8，无法安装 ctranslate2 / faster-whisper。
    pause
    exit /b 1
)

rem 自动探测可用 PyPI 镜像源（防止清华源对云主机 IDC IP 返回 HTTP 403 导致 pip 误报 from versions: none）
set "PIP_MIRROR=%VG_PIP_INDEX_URL%"
if defined PIP_MIRROR goto :mirror_ready
set "MIRROR_TMP=%TEMP%\vg_asr_mirror_%RANDOM%.txt"
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import select_working_pypi_mirror; print(select_working_pypi_mirror())" > "%MIRROR_TMP%"
if exist "%MIRROR_TMP%" (
    set /p PIP_MIRROR=<"%MIRROR_TMP%"
    del /q "%MIRROR_TMP%" 2>nul
)
:mirror_ready
if "%PIP_MIRROR%"=="" set "PIP_MIRROR=https://mirrors.aliyun.com/pypi/simple"
echo [镜像] 选用 PyPI 源: %PIP_MIRROR%
echo.

rem 关键保护：faster-whisper 默认依赖 CPU 版 onnxruntime，直接安装会覆盖破坏 myrvc 现有的 onnxruntime-gpu！
set "HAS_ORT=0"
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('onnxruntime') else 1)"
if not errorlevel 1 set "HAS_ORT=1"

echo [1/3] 正在安装 faster-whisper 及轻量简繁转换 zhconv（绝不覆盖现有 onnxruntime-gpu / torch）...
if "%HAS_ORT%"=="1" goto :install_gpu_safe

"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --prefer-binary -i "%PIP_MIRROR%" faster-whisper zhconv
if errorlevel 1 goto :pip_failed
goto :step_verify

:install_gpu_safe
echo [保护] 检测到当前环境已安装 onnxruntime，使用 --no-deps 保护 CUDA Provider 不被 CPU 版覆盖...
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --prefer-binary -i "%PIP_MIRROR%" "ctranslate2>=4.0,<5" "av>=11" "tokenizers>=0.13,<1" "huggingface_hub>=0.23" tqdm zhconv
if errorlevel 1 goto :pip_failed
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --no-deps --prefer-binary -i "%PIP_MIRROR%" faster-whisper
if errorlevel 1 goto :pip_failed
goto :step_verify

:pip_failed
echo.
echo [诊断] pip 安装失败，输出环境兼容标签供排查（请将以下内容截图发给开发者）：
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys, platform; print('Python:', sys.version); print('Arch:', platform.architecture(), platform.machine())"
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip debug --verbose 2>nul | findstr /I "Compatible tags cp3"
pause
exit /b 1

:step_verify
echo.
echo [2/3] 正在校验 ONNXRuntime GPU Provider、CUDA 12 运行库与 faster-whisper 可用性...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import ensure_windows_cuda_dll_dirs; ensure_windows_cuda_dll_dirs(); import torch, faster_whisper, ctranslate2, onnxruntime as ort; provs = ort.get_available_providers(); tc = torch.cuda.is_available(); cg = ctranslate2.get_cuda_device_count(); print(f'[自检] faster_whisper OK | torch CUDA: {tc} ({torch.version.cuda}) | ctranslate2 CUDA GPUs: {cg} | ORT: {provs}'); sys.exit(2 if (tc and cg == 0) else 0)"
if errorlevel 2 goto :fix_ct2_cuda12
if errorlevel 1 (
    echo [错误] 依赖导入自检失败，请检查上方报错信息。
    pause
    exit /b 1
)
goto :step_download

:fix_ct2_cuda12
echo [修复] 检测到 PyTorch 有 GPU 但 ctranslate2 未识别 CUDA（缺少 CUDA 12 cuBLAS/cuDNN DLL），正在补充 nvidia-cublas-cu12 / nvidia-cudnn-cu12（不影响现有 torch 与 onnxruntime-gpu）...
"%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --prefer-binary -i "%PIP_MIRROR%" nvidia-cublas-cu12 nvidia-cudnn-cu12
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import ensure_windows_cuda_dll_dirs; ensure_windows_cuda_dll_dirs(); import ctranslate2; print('[复检] ctranslate2 CUDA GPUs:', ctranslate2.get_cuda_device_count())"

:step_download
echo.
echo [3/3] 正在从魔搭 ModelScope 国内高速源预下载模型 %MODEL_NAME% 至离线目录 assets\asr\%MODEL_NAME%（支持断点续传）...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import os, pathlib, sys; sys.path.insert(0, '.'); from compute_agent.lrc_generator import download_asr_model_to_dir; p = download_asr_model_to_dir(os.environ['MODEL_NAME'], pathlib.Path('assets/asr') / os.environ['MODEL_NAME']); print('[完成] 离线 ASR 模型已就绪:', p)"
if errorlevel 1 (
    echo [错误] 模型下载失败，请检查网络连接，或直接再次运行本脚本继续断点续传。
    pause
    exit /b 1
)

echo.
echo [成功] AI 增强型逐字歌词识别依赖与离线模型已全部就绪！重启 go-compute-agent.bat 即可自动生效。
pause
