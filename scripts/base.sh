#!/bin/bash

if [ -z "${wan_animate_root}" ]; then
    echo "Error: wan_animate_root is not set."
    exit 1
fi

if [ -z "${model_path}" ]; then
    echo "Error: model_path is not set."
    exit 1
fi

export PYTHONPATH=${wan_animate_root}:$PYTHONPATH

prepend_ld_library_path() {
    if [ -n "$1" ] && [ -d "$1" ]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":$1:"*) ;;
            *) export LD_LIBRARY_PATH="$1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
        esac
    fi
}

prepend_ld_library_path "/usr/local/lib/x86_64-linux-gnu"
prepend_ld_library_path "/opt/conda/lib"
prepend_ld_library_path "${CONDA_PREFIX}/lib"

TORCH_LIB=""
for py_bin in python python3; do
    if command -v "$py_bin" >/dev/null 2>&1; then
        TORCH_LIB=$("$py_bin" -c "import torch, os; print(os.path.join(torch.__path__[0], 'lib'))" 2>/dev/null)
        if [ -n "$TORCH_LIB" ]; then
            break
        fi
    fi
done

if [ -n "$TORCH_LIB" ]; then
    prepend_ld_library_path "$TORCH_LIB"
fi

for torch_lib in /opt/conda/lib/python*/site-packages/torch/lib "${CONDA_PREFIX}"/lib/python*/site-packages/torch/lib; do
    prepend_ld_library_path "$torch_lib"
done

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=None
export PROFILING_DEBUG_LEVEL=2

echo "WanAnimate env: root=${wan_animate_root}, model=${model_path}"
