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
echo.

rem 关键保护：faster-whisper 默认依赖 CPU 版 onnxruntime，直接安装会覆盖破坏 myrvc 现有的 onnxruntime-gpu！
set "HAS_ORT=0"
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('onnxruntime') else 1)"
if not errorlevel 1 set "HAS_ORT=1"

echo [1/3] 正在安装 faster-whisper 及轻量简繁转换 zhconv（绝不覆盖现有 onnxruntime-gpu / torch）...
if "%HAS_ORT%"=="1" (
    echo [保护] 检测到当前环境已安装 onnxruntime，使用 --no-deps 保护 CUDA Provider 不被 CPU 版覆盖...
    "%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install "ctranslate2>=4.0,<5" "av>=11" "tokenizers>=0.13,<1" "huggingface_hub>=0.23" tqdm zhconv -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 安装 faster-whisper 依赖失败，请检查网络连接或 pip 源。
        pause
        exit /b 1
    )
    "%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install --no-deps faster-whisper -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 安装 faster-whisper 失败，请检查网络连接或 pip 源。
        pause
        exit /b 1
    )
) else (
    "%PYTHON_EXE%" %PYTHON_FLAGS% -m pip install faster-whisper zhconv -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] pip 安装 faster-whisper 失败，请检查网络连接或 pip 源。
        pause
        exit /b 1
    )
)

echo.
echo [2/3] 正在校验 ONNXRuntime GPU Provider 与 faster-whisper 可用性...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import faster_whisper, ctranslate2, onnxruntime as ort; provs = ort.get_available_providers(); print('[自检] faster_whisper OK | ctranslate2 CUDA GPUs:', ctranslate2.get_cuda_device_count(), '| ORT providers:', provs)"
if errorlevel 1 (
    echo [错误] 依赖导入自检失败，请检查上方报错信息。
    pause
    exit /b 1
)

echo.
echo [3/3] 正在通过镜像预下载模型 %MODEL_NAME% 至离线目录 assets\asr\%MODEL_NAME% ...
"%PYTHON_EXE%" %PYTHON_FLAGS% -c "import os, pathlib; from faster_whisper.utils import download_model; dst=pathlib.Path('assets/asr')/os.environ['MODEL_NAME']; dst.mkdir(parents=True, exist_ok=True); p=download_model(os.environ['MODEL_NAME'], output_dir=str(dst)); print('[完成] 离线 ASR 模型已就绪:', p)"
if errorlevel 1 (
    echo [错误] 模型下载失败，可尝试更换 HF_ENDPOINT 或手动下载 CTranslate2 模型放入 assets\asr\%MODEL_NAME%。
    pause
    exit /b 1
)

echo.
echo [成功] AI 增强型逐字歌词识别依赖与离线模型已全部就绪！重启 go-compute-agent.bat 即可自动生效。
pause
