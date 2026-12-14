#!/bin/bash
# ダブルクリックで手話対話・uHand操作画面を起動するスクリプト (macOS用)
set -e

cd "$(dirname "$0")"

echo "=========================================="
echo "  手話・uHand を起動します"
echo "=========================================="

# 既にポート8000で動いている古いプロセスがあれば終了
OLD_PIDS=$(lsof -ti:8000 2>/dev/null || true)
if [ -n "$OLD_PIDS" ]; then
    echo "既存のサーバーを終了しています..."
    kill $OLD_PIDS 2>/dev/null || true
    sleep 1
fi

# 初回のみ仮想環境を自動作成
if [ ! -x ".venv/bin/python" ]; then
    echo "初回セットアップ: Python仮想環境 (.venv) を作成しています..."
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
fi

# Ollama が入っていれば自動起動 & モデル未取得なら自動で qwen2.5:7b を取得
if command -v ollama >/dev/null 2>&1; then
    if ! curl -s --noproxy '*' http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        echo "ローカルLLM (Ollama) を起動しています..."
        nohup ollama serve >/tmp/ollama_hand_sign.log 2>&1 &
        sleep 2
    fi
    if ! ollama list 2>/dev/null | grep -q "qwen2.5:"; then
        echo "初回のみローカルLLM (qwen2.5:7b 約4.7GB) をダウンロードします..."
        ollama pull qwen2.5:7b || true
    fi
else
    echo "※ Ollama が未インストールのため「即答モード」で起動します。"
    echo "  ローカルLLM対話を使う場合は https://ollama.com から Ollama を入れて再起動してください。"
fi

# 2秒後にブラウザを自動で開く
(sleep 2 && open "http://localhost:8000") &

echo "起動中: http://localhost:8000"
echo "終了するには Ctrl+C を押すか、このウィンドウを閉じてください。"
exec .venv/bin/python src/ui/dashboard.py
