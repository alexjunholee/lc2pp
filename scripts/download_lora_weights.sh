#!/usr/bin/env bash
# Download and verify pretrained LC2++ LoRA adapters (8 sequences across KITTI-360, VIVID++, Boreas)
# and optional GPS-free VIVID++ cross-session ground-truth metadata from GitHub Release v1.0.0.
set -euo pipefail

REPO="${LC2PP_REPO:-alexjunholee/lc2pp}"
TAG="${LC2PP_RELEASE_TAG:-v1.0.0}"
WORK_DIR="${LC2PP_WORK_DIR:-./work}"
INCLUDE_VIVID_GT="${INCLUDE_VIVID_GT:-1}"

LORA_TAR="lc2pp-lora-adapters-v1.0.tar.gz"
LORA_SHA="45980774382bf17d7ab6d554e95b91e17f593c475f2eeda51d91a59b137a9f53"

VIVID_TAR="lc2pp-vivid-gt-v3.tar.gz"
VIVID_SHA="102dbb5b5e272953ec734e191f41237b51aa14066ea92fc00c77134d3a365984"

mkdir -p "$WORK_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

download_and_verify() {
  local asset="$1"
  local expected_sha="$2"
  local url="https://github.com/${REPO}/releases/download/${TAG}/${asset}"
  local dst="${TMP_DIR}/${asset}"
  echo "[LC2++] Downloading ${url} ..."
  curl -fL --retry 3 --progress-bar "$url" -o "$dst"
  echo "${expected_sha}  ${dst}" | sha256sum -c -
  tar -xzf "$dst" -C "$WORK_DIR"
}

download_and_verify "$LORA_TAR" "$LORA_SHA"
echo "[LC2++] Extracted 8 pretrained LoRA adapters under ${WORK_DIR}/adapters/<dataset>/<seq>/pretrained/"

if [ "$INCLUDE_VIVID_GT" = "1" ]; then
  download_and_verify "$VIVID_TAR" "$VIVID_SHA"
  echo "[LC2++] Extracted VIVID++ cross-session GT metadata under ${WORK_DIR}/gt_vivid_v3/"
fi

echo "[LC2++] Done."
