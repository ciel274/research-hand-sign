#!/bin/bash
# ダブルクリックで手話対話・uHand操作画面を起動するスクリプト (macOS用)
set -e

cd "$(dirname "$0")"

echo "=========================================="
echo "  手話対話・uHand操作 を起動します"
echo "=========================================="

# 既にポート8000で動いている古いプロセスがあれば終了
OLD_PIDS=$(lsof -ti:8000 2>/dev/null || true)
if [ -n "$OLD_PIDS" ]; then
    echo "既存のサーバーを終了しています..."
    kill $OLD_PIDS 2>/dev/null || true
    sleep 1
fi

# Ollama が入っていればバックグラウンド起動（既に起動中ならそのまま）
if command -v ollama >/dev/null 2>&1; then
    if ! curl -s --noproxy '*' http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        echo "ローカルLLM (Ollama) を起動しています..."
        nohup ollama serve >/tmp/ollama_hand_sign.log 2>&1 &
        sleep 2
    fi
fi

# 2秒後にブラウザを自動で開く
(sleep 2 && open "http://localhost:8000") &

PYTHON_BIN=".venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "起動中: http://localhost:8000"
echo "終了するにはこのウィンドウで Ctrl+C を押すか、ウィンドウを閉じてください。"
exec "$PYTHON_BIN" src/ui/dashboard.py
