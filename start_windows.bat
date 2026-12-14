@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo   手話・uHand を起動します
echo ==========================================

if not exist ".venv\Scripts\python.exe" (
    echo 初回セットアップ: Python仮想環境 (.venv) を作成しています...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

where ollama >nul 2>nul
if %errorlevel%==0 (
    ollama list | findstr /i "qwen2.5:" >nul 2>nul
    if errorlevel 1 (
        echo 初回のみローカルLLM (qwen2.5:7b 約4.7GB) をダウンロードします...
        ollama pull qwen2.5:7b
    )
) else (
    echo ※ Ollama が未インストールのため「即答モード」で起動します。
    echo   ローカルLLM対話を使う場合は https://ollama.com から Ollama を入れて再起動してください。
)

start "" http://localhost:8000
python src\ui\dashboard.py
pause
