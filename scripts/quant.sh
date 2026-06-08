#!/bin/bash
set -euo pipefail

wan_animate_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lightx2v_root="$(cd "${wan_animate_root}/../LightX2V" && pwd)"
convert_dir="${wan_animate_root}/tools/convert"

export PYTHONPATH="${wan_animate_root}:${PYTHONPATH:-}"

model_path="${wan_animate_root}/models/Wan2.2-Animate-14B"
lora_path1="${lightx2v_root}/lora_models/lightx2v_I2V_14B_720p_cfg_step_distill_rank_128_bf16.safetensors"
lora_path2="${lightx2v_root}/lora_models/FastWan_T2V_14B_480p_lora_rank_128_bf16.safetensors"
lora_path3="${model_path}/ft_lora/first_frame_fixed_3k.safetensors"
lora_path4="${model_path}/ft_lora/Wan21_AccVid_T2V_14B_lora_rank32_fp16.safetensors"

output_merged_path="${wan_animate_root}/Wan2.2-Animate-14B-Merged-720-r128"
output_path="${wan_animate_root}/Wan2.2-Animate-14B-FP8-FT_12k_data_first_frame_fixed_3k"

cd "${convert_dir}"

# echo "Quantizing model..."
# python converter.py \
#     --source "$model_path" \
#     --output "$output_path" \
#     --output_ext .safetensors \
#     --output_name wan_animate_fp8 \
#     --linear_type fp8 \
#     --model_type wan_animate_dit \
#     --quantized \
#     --single_file

# echo "Merging LoRA 1..."
# python converter.py \
#     --source "$model_path" \
#     --output "$output_merged_path" \
#     --output_name wan22_animate_merged_distill_lora1 \
#     --model_type wan_animate_dit \
#     --lora_path "$lora_path1" \
#     --lora_strength 1.0 \
#     --single_file

# echo "Merging LoRA 2..."
# python converter.py \
#     --source "$output_merged_path/wan22_animate_merged_distill_lora1.safetensors" \
#     --output "$output_merged_path" \
#     --output_name wan22_animate_merged_distill_lora2 \
#     --model_type wan_animate_dit \
#     --lora_path "$lora_path2" \
#     --lora_strength 1.0 \
#     --single_file

echo "Merging LoRA 3..."
python converter.py \
    --source "$output_merged_path/wan22_animate_merged_distill_lora2.safetensors" \
    --output "$output_merged_path" \
    --output_name wan22_animate_merged_distill_lora_proxy \
    --model_type wan_animate_dit \
    --lora_path "$lora_path3" \
    --lora_strength 1.0 \
    --single_file

python converter.py \
    --source "$output_merged_path/wan22_animate_merged_distill_lora_proxy.safetensors" \
    --output "$output_merged_path" \
    --output_name wan22_animate_merged_distill_lora_proxy \
    --model_type wan_animate_dit \
    --lora_path "$lora_path4" \
    --lora_strength 0.5 \
    --single_file

echo "Quantizing model..."
python converter.py \
    --source "$output_merged_path/wan22_animate_merged_distill_lora_proxy.safetensors" \
    --output "$output_path" \
    --output_ext .safetensors \
    --output_name wan_animate_fp8 \
    --linear_type fp8 \
    --model_type wan_animate_dit \
    --quantized \
    --single_file
