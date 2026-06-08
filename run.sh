sudo docker run --rm -it --gpus all \
  -p 7863:7863 \
  -v /home/itsthanhtung/tungdo/code/wan_animate/WanAnimate:/workspace/LightX2V \
  -v /home/itsthanhtung/tungdo/code/wan_animate/Wan2.2-Animate-14B:/workspace/LightX2V/models/Wan2.2-Animate-14B \
  itsthanhtung/lightx2v:latest bash