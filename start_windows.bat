@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo   手話対話・uHand操作 を起動します
echo ==========================================

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

start "" http://localhost:8000
python src\ui\dashboard.py
pause
