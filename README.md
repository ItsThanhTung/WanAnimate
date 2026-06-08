# WanAnimate

Standalone wrapper for **Wan 2.2 Animate** inference (preprocess + MimicMotion-style tiled generation).

## Quick start (Docker)

Pull the pre-built image from Docker Hub:

```bash
docker pull itsthanhtung/lightx2v:latest
```

Run an interactive GPU container:

```bash
cd WanAnimate
bash run.sh
```

Inside the container:

```bash
bash setup.sh
bash scripts/run_animate.sh
```

> `run.sh` mounts this folder into the container. Adjust volume paths in `run.sh` if your host layout differs.

---

## Models

### Base model

You still need the **Wan 2.2 Animate 14B** base weights (for T5, CLIP, VAE, and preprocess checkpoints):

- Mount or place at `models/Wan2.2-Animate-14B/`
- Must include `process_checkpoint/` for pose/face preprocessing

### Pre-quantized FP8 DiT (recommended)

The fine-tuned FP8 DiT weights are hosted on Hugging Face:

https://huggingface.co/itsthanhtung/storage/blob/main/wan_animate_fp8.safetensors

Clone the repo and copy the checkpoint into WanAnimate:

```bash
cd WanAnimate

# requires git-lfs
git lfs install
git clone https://huggingface.co/itsthanhtung/storage

mkdir -p Wan2.2-Animate-14B-FP8-FT
cp storage/wan_animate_fp8.safetensors Wan2.2-Animate-14B-FP8-FT/
```

Or download a single file with the Hugging Face CLI:

```bash
pip install huggingface_hub
huggingface-cli download itsthanhtung/storage wan_animate_fp8.safetensors \
    --local-dir Wan2.2-Animate-14B-FP8-FT
```

`configs/wan_animate.json` expects the file at:

```
Wan2.2-Animate-14B-FP8-FT/wan_animate_fp8.safetensors
```

(path is relative to the WanAnimate root when running inference)

### Quantize your own model (optional)

If you want to merge LoRA and quantize yourself instead of using the Hugging Face checkpoint:

```bash
bash setup.sh
bash scripts/quant.sh
```

---

## Input data

Place files under `data/`:

| Path | Content |
|------|---------|
| `data/reference_images/08.jpg` | Reference portrait (edit `refer_name` in `scripts/run_animate.sh`) |
| `data/dancing_video/*.mp4` | Driving motion videos |

Outputs are written to `data/save_results/`.

---

## Run inference

```bash
bash setup.sh              # copy code from ../LightX2V, link base model
bash scripts/run_animate.sh
```

---

## Resolution / video size

**Important:** output video size is **not** controlled by `target_height` / `target_width` in `configs/wan_animate.json`.

Those fields in the JSON config are inference hints only. The actual preprocess and output resolution is set in **`scripts/run_animate.sh`**:

```bash
target_width=512
target_height=512
```

These values are passed to preprocess as `--resolution_area ${target_width} ${target_height}`. They define a **target pixel area** (`width × height`), not exact output dimensions. The final frame size follows the source aspect ratio (snapped to multiples of 16).

To change output resolution, edit `scripts/run_animate.sh` lines 9–10 — **do not** rely on `configs/wan_animate.json` for this.

---

## Config (`configs/wan_animate.json`)

Use this file for inference settings such as:

| Field | Purpose |
|-------|---------|
| `infer_steps` | Diffusion steps |
| `refert_num` | Temporal overlap for MimicMotion-style tiling |
| `animate_mimicmotion_style` | Enable tiled long-video denoising |
| `dit_quantized_ckpt` | Path to FP8 DiT weights (relative to WanAnimate root) |

Resolution for generation comes from the preprocessed `src_pose.mp4` (driven by `run_animate.sh`), not from `target_height` / `target_width` in this JSON.

---

## Layout

```
WanAnimate/
├── setup.sh                 # copy code + link models/checkpoints
├── run.sh                   # launch Docker container
├── dockerfiles/
├── scripts/
│   ├── base.sh              # env vars (PYTHONPATH, DTYPE, CUDA alloc)
│   ├── run_animate.sh       # preprocess → infer batch loop
│   └── quant.sh             # merge LoRA + FP8 quantize (optional)
├── configs/
│   └── wan_animate.json     # inference config (steps, FP8 ckpt, tiling)
├── data/
│   ├── reference_images/
│   ├── dancing_video/
│   └── save_results/
├── models/
│   └── Wan2.2-Animate-14B/  # base model (symlink or mount)
├── Wan2.2-Animate-14B-FP8-FT/
│   └── wan_animate_fp8.safetensors   # from Hugging Face
├── lightx2v/                # copied from LightX2V
├── lightx2v_platform/
├── tools/preprocess/
└── tools/convert/
```

---

## Local setup (without Docker)

```bash
cd WanAnimate
bash setup.sh
pip install -r requirements.txt
bash scripts/run_animate.sh
```

Re-run `bash setup.sh` to refresh copied code from `../LightX2V` after upstream changes.

---

## Pipeline

1. **Preprocess** — pose retarget → `src_pose.mp4`, `src_face.mp4`, `src_ref.png`
2. **Infer** — `python -m lightx2v.infer` with MimicMotion-style tiled denoising

---

## Prerequisites

- GPU with CUDA
- Python 3.10+ (if running locally)
- Docker + NVIDIA Container Toolkit (if using Docker)
- Base model: `Wan2.2-Animate-14B` with `process_checkpoint/`
- FP8 DiT: `wan_animate_fp8.safetensors` from [Hugging Face](https://huggingface.co/itsthanhtung/storage)
