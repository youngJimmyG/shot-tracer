#!/bin/zsh
# Start Shot Tracer on this Mac: http://localhost:7790 (and https on 7791 for the phone).
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

# Homebrew's plain ffmpeg no longer has the HDR converter (zscale); ffmpeg-full does. Prefer it.
for d in /opt/homebrew/opt/ffmpeg-full/bin /usr/local/opt/ffmpeg-full/bin; do
  [[ -x "$d/ffmpeg" ]] && export PATH="$d:$PATH" && break
done
command -v ffmpeg >/dev/null || { echo "ffmpeg is missing: brew install ffmpeg-full"; exit 1; }
if ! ffmpeg -hide_banner -filters 2>/dev/null | grep -q " zscale "; then
  echo "This ffmpeg can't convert iPhone HDR video. Run:  brew install ffmpeg-full   then start this again."
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt   # quick when nothing changed

# ball detector weights (Ultralytics' official release), fetched once
if [[ ! -f yolo11s.pt ]]; then
  echo "Downloading the ball detector (yolo11s, ~19 MB)…"
  .venv/bin/python -c "from ultralytics import YOLO; YOLO('yolo11s.pt')"
fi
# body-pose weights (official release) for the shooter's jump and distance
if [[ ! -f yolo11s-pose.pt ]]; then
  echo "Downloading the body-pose model (yolo11s-pose, ~20 MB)…"
  .venv/bin/python -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt')"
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
