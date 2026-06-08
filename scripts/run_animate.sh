#!/bin/bash
wan_animate_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
model_path=${wan_animate_root}/models/Wan2.2-Animate-14B
video_root=${wan_animate_root}/data/dancing_video
result_root=${wan_animate_root}/data/save_results
refer_root=${wan_animate_root}/data/reference_images

# inference resolution (width x height pixel area)
target_width=512
target_height=512

# configs/wan_animate.json          -> 1280x720, 3k iter FP8 ckpt
# configs/wan_animate_512x256.json -> low-res area preset
config_json=${wan_animate_root}/configs/wan_animate.json

for refer_name in 08; do
    refer_path=${refer_root}/${refer_name}.jpg

    use_flux=false
    export CUDA_VISIBLE_DEVICES=0

    source "${wan_animate_root}/scripts/base.sh"

    shopt -s nullglob
    for video_path in "${video_root}"/*.mp4; do
        [[ -f "${video_path}" ]] || continue
        video_name=$(basename "${video_path}" .mp4)
        name=${refer_name}/${video_name}
        process_dir=${result_root}/animate/process_results_${use_flux}/${refer_name}/${video_name}
        mkdir -p "${process_dir}"
        mkdir -p "$(dirname "${result_root}/${name}_3k_iter_ft_mimic.mp4")"

        echo "========== ${video_path} =========="

        preprocess_args=(
            --ckpt_path ${model_path}/process_checkpoint
            --video_path "$video_path"
            --refer_path "$refer_path"
            --save_path "$process_dir"
            --resolution_area ${target_width} ${target_height}
            --retarget_flag
        )
        [[ "$use_flux" == true ]] && preprocess_args+=(--use_flux)
        python "${wan_animate_root}/tools/preprocess/preprocess_data.py" "${preprocess_args[@]}"

        if [[ "$use_flux" == true ]]; then
            src_ref_images=${process_dir}/refer_edit.png
        else
            src_ref_images=${process_dir}/src_ref.png
        fi

        echo "refer_path: $src_ref_images"
        cd "${wan_animate_root}"
        python -m lightx2v.infer \
            --model_cls wan2.2_animate \
            --task animate \
            --image_path "$src_ref_images" \
            --model_path "$model_path" \
            --config_json "${config_json}" \
            --src_pose_path "${process_dir}/src_pose.mp4" \
            --src_face_path "${process_dir}/src_face.mp4" \
            --src_ref_images "$src_ref_images" \
            --prompt "视频中的人在做动作" \
            --negative_prompt "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" \
            --save_result_path "${result_root}/${name}_3k_iter_ft_mimic.mp4"
    done
done
