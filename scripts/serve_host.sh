#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8765}"
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo '127.0.0.1')"

echo "Starting Radio Enterprise server (caffeinate prevents Mac idle sleep while running)..."
echo "  Local:   http://127.0.0.1:${PORT}/"
echo "  LAN:     http://${LAN_IP}:${PORT}/"
echo ""
echo "Note: Auth is a prototype stub. For external access over ngrok, add auth (e.g. ngrok http ${PORT} --basic-auth='user:pass')."

exec caffeinate -i uv run radio serve runs/mixed5_reg4_asl_448/bundle \
  --detector runs/wbf_frcnn512_fcos768 \
  --host 0.0.0.0 \
  --port "${PORT}"
