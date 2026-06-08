#!/bin/bash
# Copy LightX2V code into this wrapper; symlink models/checkpoints only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIGHTX2V_ROOT="$(cd "${ROOT}/../LightX2V" && pwd)"
REPO_ROOT="$(cd "${ROOT}/.." && pwd)"

copy_tree() {
    local src="$1"
    local dst="$2"
    if [[ ! -e "$src" ]]; then
        echo "Skip missing: $src"
        return 0
    fi
    rm -rf "$dst"
    cp -a "$src" "$dst"
    echo "Copied: ${src} -> ${dst}"
}

link_dir() {
    local src="$1"
    local dst="$2"
    if [[ ! -e "$src" ]]; then
        echo "Skip missing: $src"
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    if [[ -e "$dst" && ! -L "$dst" ]]; then
        echo "Exists (directory): $dst"
        return 0
    fi
    if [[ -L "$dst" ]]; then
        rm "$dst"
    elif [[ -d "$dst" ]]; then
        rmdir "$dst" 2>/dev/null || { echo "Exists (not empty): $dst"; return 0; }
    fi
    ln -s "$src" "$dst"
    echo "Linked: $dst -> $src"
}

copy_tree "${LIGHTX2V_ROOT}/lightx2v" "${ROOT}/lightx2v"
copy_tree "${LIGHTX2V_ROOT}/lightx2v_platform" "${ROOT}/lightx2v_platform"
mkdir -p "${ROOT}/tools"
copy_tree "${LIGHTX2V_ROOT}/tools/preprocess" "${ROOT}/tools/preprocess"
copy_tree "${LIGHTX2V_ROOT}/tools/convert" "${ROOT}/tools/convert"
copy_tree "${LIGHTX2V_ROOT}/DWT_IDWT" "${ROOT}/DWT_IDWT"

mkdir -p "${ROOT}/data/save_results"
copy_tree "${LIGHTX2V_ROOT}/reference_images" "${ROOT}/data/reference_images"
copy_tree "${LIGHTX2V_ROOT}/dancing_video" "${ROOT}/data/dancing_video"

MODEL_ROOT="${REPO_ROOT}/Wan2.2-Animate-14B"

link_dir "${MODEL_ROOT}" "${ROOT}/models/Wan2.2-Animate-14B"

for ckpt_dir in \
    Wan2.2-Animate-14B-FP8-FT_12k_data_first_frame_fixed \
    Wan2.2-Animate-14B-FP8-FT_12k_data_first_frame_fixed_3k \
    Wan2.2-Animate-14B-FP8-FT \
    Wan2.2-Animate-14B-FP8; do
    link_dir "${LIGHTX2V_ROOT}/${ckpt_dir}" "${ROOT}/${ckpt_dir}"
done

echo "WanAnimate setup complete. Run: bash scripts/run_animate.sh"
