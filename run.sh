#!/bin/zsh
# Start Shot Tracer on this Mac: http://localhost:7790 (and https on 7791 for the phone).
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

command -v ffmpeg >/dev/null || { echo "ffmpeg is missing: brew install ffmpeg"; exit 1; }
ffmpeg -hide_banner -filters 2>/dev/null | grep -q " zscale " || echo "warning: this ffmpeg has no zscale filter; HDR clips will fail (brew reinstall ffmpeg)"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

if [[ ! -f certs/cert.pem ]]; then
  mkdir -p certs
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=shot-tracer" \
    -keyout certs/key.pem -out certs/cert.pem 2>/dev/null
fi

IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "this-mac")
echo "Shot Tracer:"
echo "  on this Mac:     http://localhost:7790"
echo "  on your iPhone:  http://$IP:7790   (or https://$IP:7791)"

.venv/bin/uvicorn server:app --host 0.0.0.0 --port 7791 \
  --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem --log-level warning &
HTTPS_PID=$!
trap "kill $HTTPS_PID 2>/dev/null" EXIT
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 7790 --log-level warning
