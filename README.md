# WanAnimate

Standalone wrapper for **Wan 2.2 Animate** inference (preprocess + MimicMotion-style tiled generation).

`setup.sh` **copies** code from [LightX2V](../LightX2V) and **symlinks** model/checkpoint dirs only.

## Layout

```
WanAnimate/
├── setup.sh                 # copy code + link models/checkpoints
├── run.sh                   # launch dev container (same host paths)
├── dockerfiles/             # copied from LightX2V + Dockerfile_wanimate
├── scripts/
│   ├── base.sh              # env vars (PYTHONPATH, DTYPE, CUDA alloc)
│   ├── run_animate.sh       # preprocess → infer batch loop
│   └── quant.sh             # merge LoRA + FP8 quantize
├── configs/
│   ├── wan_animate.json           # 720p, 3k-iter FP8 ckpt
│   └── wan_animate_512x256.json    # low-res area preset
├── data/
│   ├── reference_images/    # copied from LightX2V (or add your own)
│   ├── dancing_video/       # copied from LightX2V (or add your own)
│   └── save_results/        # outputs
├── models/
│   └── Wan2.2-Animate-14B/  # symlink → ../Wan2.2-Animate-14B
├── lightx2v/                # copy of LightX2V/lightx2v
├── lightx2v_platform/       # copy of LightX2V/lightx2v_platform
└── tools/preprocess/        # copy of LightX2V/tools/preprocess
└── tools/convert/           # copy of LightX2V/tools/convert (converter.py)
```

## Prerequisites

- GPU with CUDA
- Python 3.10+
- Parent repo layout:
  - `../LightX2V/` — source for code copy
  - `../Wan2.2-Animate-14B/` — base model + `process_checkpoint/` (symlinked)
  - FP8 DiT checkpoints under `../LightX2V/Wan2.2-Animate-14B-FP8-*` (symlinked)

## Quick start

```bash
cd WanAnimate
bash setup.sh
pip install -r requirements.txt

bash scripts/run_animate.sh
```

Re-run `bash setup.sh` to refresh copied code from LightX2V after upstream changes.

## Quantize model

Merge LoRA weights and produce FP8 checkpoint (requires prior LoRA merge steps 1–2 if starting from base model):

```bash
bash setup.sh
bash scripts/quant.sh
```

Output: `Wan2.2-Animate-14B-FP8-FT_12k_data_first_frame_fixed_3k/wan_animate_fp8.safetensors`

## Pipeline

1. **Preprocess** — pose retarget, `src_pose.mp4`, `src_face.mp4`, `src_ref.png`
2. **Infer** — `python -m lightx2v.infer` with `wan2.2_animate`, MimicMotion tiling, encoder cache

Edit `scripts/run_animate.sh`:

| Variable | Purpose |
|----------|---------|
| `target_width`, `target_height` | Preprocess pixel **area** (`width × height`) |
| `config_json` | Inference config (resolution hint + FP8 ckpt path) |
| `refer_name` | Reference image id under `data/reference_images/` |

## Config notes

- `dit_quantized_ckpt` paths are **relative to WanAnimate root** (run from there).
- Actual output resolution follows preprocessed `src_pose.mp4` frame size (area-based resize, aspect preserved).
- MimicMotion tiling: `refert_num=8` latent overlap, encoder outputs cached per tile.

## Docker / tmux

Interactive dev container (preserves host symlinks from `setup.sh`):

```bash
cd WanAnimate
bash run.sh

# inside container
bash setup.sh
bash scripts/run_animate.sh
```

Build a standalone WanAnimate image (run `bash setup.sh` first so code is present):

```bash
cd WanAnimate
bash setup.sh
docker build -f dockerfiles/Dockerfile_wanimate -t wanimate:latest .
```

For the full LightX2V dev image and FP8 checkpoint mounts, use `../LightX2V/run.sh`.
