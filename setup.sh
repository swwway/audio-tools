#!/usr/bin/env bash
# Puts Python packages in .venv and the speech models in models/, both next to this file. Safe to run again.
set -euo pipefail
MODELS=${AUDIO_TOOLS_MODELS:-}
if [ -n "$MODELS" ]; then
  mkdir -p "$MODELS"
  MODELS=$(cd "$MODELS" && pwd)
fi
cd "$(dirname "${BASH_SOURCE[0]}")"

missing=()
for tool in ffmpeg ffprobe curl bzip2 tar python3; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "ERROR: not installed: ${missing[*]} (Debian, Ubuntu: apt install ffmpeg curl bzip2 python3-venv; macOS: brew install ffmpeg)" >&2
  exit 1
fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
  echo "ERROR: Python 3.11 or newer is needed, found $(python3 -V)" >&2
  exit 1
}

[ -x .venv/bin/pip ] || python3 -m venv .venv
.venv/bin/pip install -q --no-cache-dir --disable-pip-version-check -r requirements.txt

MODELS=${MODELS:-$PWD/models}
mkdir -p "$MODELS/giga-am-v4"
cd "$MODELS"

sums() {
  cat <<'EOF'
f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498  3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6  silero_vad.onnx
fb46dc31e87e4984dae9a2505dceb2cb9bf7b45dc12992dd09425dc0a773ce9d  giga-am-v4/encoder.int8.onnx
af4b2b18119edd8886f7f1707e425fdf6d33b04fecee10694946c097b75073d2  giga-am-v4/decoder.onnx
5dd00da87105cefba92ee239a04d6e1fdb8b22c3e8240223aa435da732828aee  giga-am-v4/joiner.onnx
4af4f59269ff664ea6a55838b12fa0cb5e07bd5e019202b4d38b3fbc9275e923  giga-am-v4/tokens.txt
EOF
}
check() {
  if command -v sha256sum >/dev/null; then sha256sum -c -; else shasum -a 256 -c -; fi
}
verify() { sums | check; }

if ! verify >/dev/null 2>&1; then
  RELEASES=https://github.com/k2-fsa/sherpa-onnx/releases/download
  GIGA=sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28
  NEW=$(mktemp -d "$MODELS/.new-XXXXXX")
  trap 'rm -rf "$NEW"' EXIT
  cd "$NEW"
  echo "downloading models, about 300 MB"
  # "recongition" is how the release is spelled
  curl -sSLfO --retry 3 "$RELEASES/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" & p1=$!
  curl -sSLfO --retry 3 "$RELEASES/asr-models/silero_vad.onnx" & p2=$!
  curl -sSLfO --retry 3 "$RELEASES/asr-models/$GIGA.tar.bz2" & p3=$!
  wait $p1
  wait $p2
  wait $p3
  echo "e4221f872c942dd8b552df3c855eb7a7a01ab11893a0aceae7578bef2b5b2b23  $GIGA.tar.bz2" | check
  mkdir giga-am-v4
  tar --no-same-owner -xjf "$GIGA.tar.bz2"
  for f in encoder.int8.onnx decoder.onnx joiner.onnx tokens.txt LICENSE; do
    mv "$GIGA/$f" giga-am-v4/
  done
  verify
  mv -f giga-am-v4/* "$MODELS/giga-am-v4/"
  mv -f ./*.onnx "$MODELS/"
  cd "$MODELS"
fi
verify >/dev/null

echo "READY: .venv, models in $MODELS"
