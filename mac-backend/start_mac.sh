#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

HOST_NAME="$(scutil --get LocalHostName 2>/dev/null || hostname -s)"
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo '127.0.0.1')"

echo ""
echo "================================================================"
echo "  Perplexity Lens Compute Server (Apple Silicon MPS)"
echo "  Paste either URL into Perplexity Lens -> Engine -> Remote URL:"
echo "    http://${HOST_NAME}.local:8000"
echo "    http://${LAN_IP}:8000"
echo "================================================================"
echo ""

# Default: Qwen2.5-7B Base+Instruct + Desklib DeBERTa-v3-large
# Override with e.g. DEFAULT_LM=qwen2.5-3b-pair ./start_mac.sh
exec uvicorn server:app --host 0.0.0.0 --port "${PORT:-8000}"
