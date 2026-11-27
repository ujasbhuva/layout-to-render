#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac: the ltx-2-mlx port (pinned and patched) and the model weights.
#
# Usage: scripts/setup.sh            (picks the int8 pack with 32 GB+ RAM, else int4)
#        PACK=q4 scripts/setup.sh    (force a pack: q4 or q8)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PORT_URL=https://github.com/dgrauet/ltx-2-mlx.git
PORT_COMMIT=5f3447d663a2ce2a0c033e322f019ce4bd1b83a1
PATCH="$ROOT/patches/ltx-2-mlx-ic-lora.patch"

for tool in uv ffmpeg git; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Install it with: brew install $tool"; exit 1; }
done
[[ $(uname -m) == arm64 ]] || { echo "This setup needs an Apple Silicon Mac."; exit 1; }

# 1. The MLX port, pinned to the commit the patch was written against
if [[ ! -d "$ROOT/ltx-2-mlx/.git" ]]; then
  git clone --filter=blob:none "$PORT_URL" "$ROOT/ltx-2-mlx"
  git -C "$ROOT/ltx-2-mlx" checkout --quiet "$PORT_COMMIT"
fi
if git -C "$ROOT/ltx-2-mlx" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "Patch already applied."
else
  git -C "$ROOT/ltx-2-mlx" apply "$PATCH"
  echo "Patch applied."
fi
(cd "$ROOT/ltx-2-mlx" && uv sync)

# 2. Pick the model pack from RAM: int8 is sharper but its 16 GB text encoder needs 32 GB+ RAM
ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [[ -z "${PACK:-}" ]]; then
  if (( ram_gb >= 32 )); then PACK=q8; else PACK=q4; fi
fi
echo "RAM: ${ram_gb} GB -> using the ${PACK} pack"

# 3. Download weights (gated: accept the terms on both model pages first, then log in)
hf() { (cd "$ROOT/ltx-2-mlx" && uv run --quiet hf "$@"); }
if ! hf auth whoami >/dev/null 2>&1; then
  echo "Not logged in to Hugging Face. Run:  (cd ltx-2-mlx && uv run hf auth login)  then re-run this script."
  exit 1
fi
hf download "dgrauet/ltx-2.5-mlx-${PACK}" --local-dir "$ROOT/models/ltx-2.5-mlx-${PACK}" \
  --exclude "transformer-dev.safetensors" \
  --exclude "ltx-2.5-22b-distilled-lora-450-bf16.safetensors" \
  --exclude "temporal_upscaler*"
hf download Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render \
  ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors --local-dir "$ROOT/models/layout-to-render"

echo
echo "Setup done. Next: uv run scripts/pipeline.py --dry-run"
