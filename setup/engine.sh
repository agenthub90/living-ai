#!/bin/bash
# Inside the Linux that belongs to Living AI alone (setup/install.ps1 makes it): Python, the packages, the drawing engine. Again and again without harm.
# engine.sh <project folder> <uv version>
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive UV_LINK_MODE=hardlink PATH="$HOME/.local/bin:$PATH"
P="$1"; H="$HOME/living-ai"; mkdir -p "$H/models" "$H/idle"; cd "$H"
if ! ldconfig -p | grep -q libGL.so.1 || ! command -v curl >/dev/null || ! command -v gcc >/dev/null; then
  apt-get update -qq; apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0t64 libegl1 libgles2 curl ca-certificates build-essential >/dev/null
fi
command -v uv >/dev/null || curl -LsSf "https://astral.sh/uv/$2/install.sh" | env UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1
[ -x venv-avatar/bin/python ] || uv venv -q --python 3.11 venv-avatar
uv pip install -q --python venv-avatar/bin/python --exclude-newer 2026-12-25T00:00:00Z --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  --override <(printf 'torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\n') -r "$P/setup/requirements-engine.txt"
if [ ! -d flashhead/flash_head ]; then
  C=8ca0f753181ec972eb6eff8455638f0878a74317
  curl -fsSL -o f.zip "https://github.com/Soul-AILab/SoulX-FlashHead/archive/$C.zip"; rm -rf f.new; venv-avatar/bin/python -m zipfile -e f.zip f.new; rm -rf flashhead; mv "f.new/SoulX-FlashHead-$C" flashhead; rm -rf f.zip f.new
fi
venv-avatar/bin/python - <<'P'
import torch
assert torch.cuda.is_available(), "Linux does not see the graphics card"
print("engine ready:", torch.__version__, torch.cuda.get_device_name(0))
P
uv cache clean -q || true                              # as large as the packages themselves
