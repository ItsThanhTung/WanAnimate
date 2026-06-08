import gc
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

try:
    from decord import VideoReader
except ImportError:
    VideoReader = None
    logger.info("If you want to run animate model, please install decord.")


from lightx2v.models.input_encoders.hf.animate.face_encoder import FaceEncoder
from lightx2v.models.input_encoders.hf.animate.motion_encoder import Generator
from lightx2v.models.networks.wan.animate_model import WanAnimateModel
from lightx2v.models.runners.wan.wan_runner import WanRunner, build_wan_model_with_lora
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import *
from lightx2v.utils.profiler import *
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.utils import load_weights, remove_substrings_from_keys
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("wan2.2_animate")
class WanAnimateRunner(WanRunner):
    def __init__(self, config):
        super().__init__(config)
        assert self.config["task"] == "animate"
        self.pose_video_reader = None
        self.face_video_reader = None
        self.bg_video_reader = None
        self.mask_video_reader = None
        self.real_frame_len = 0
        self.target_frame_len = 0

    def inputs_padding(self, array, target_len):
        idx = 0
        flip = False
        target_array = []
        while len(target_array) < target_len:
            target_array.append(deepcopy(array[idx]))
            if flip:
                idx -= 1
            else:
                idx += 1
            if idx == 0 or idx == len(array) - 1:
                flip = not flip
        return target_array[:target_len]

    def get_valid_len(self, real_len, clip_len=81, overlap=1):
        real_clip_len = clip_len - overlap
        last_clip_num = (real_len - overlap) % real_clip_len
        if last_clip_num == 0:
            extra = 0
        else:
            extra = real_clip_len - last_clip_num
        target_len = real_len + extra
        return target_len

    @staticmethod
    def _reflect_index(i: int, n: int) -> int:
        """
        Map an index i (can be >= n) into [0, n-1] using "bounce" reflection:
        0,1,2,...,n-1,n-2,...,1,0,1,2,...
        This matches the spirit of `inputs_padding()` but without materializing the full padded array.
        """
        if n <= 1:
            return 0
        period = 2 * (n - 1)
        j = i % period
        if j >= n:
            j = period - j
        return int(j)

    def _get_segment_frame_indices(self, start: int, end: int) -> list[int]:
        # Segment indices are defined over the *padded* timeline [0, target_frame_len),
        # then reflected back into the real timeline [0, real_frame_len).
        idxs = []
        for i in range(start, end):
            idxs.append(self._reflect_index(i, self.real_frame_len))
        return idxs

    def _read_pose_frames(self, idxs: list[int]) -> np.ndarray:
        assert self.pose_video_reader is not None
        return self.pose_video_reader.get_batch(idxs).asnumpy()

    def _read_face_frames(self, idxs: list[int]) -> np.ndarray:
        assert self.face_video_reader is not None
        return self.face_video_reader.get_batch(idxs).asnumpy()

    @staticmethod
    def _temporal_blend_weights(length: int, device: torch.device) -> torch.Tensor:
        # Triangular weights matching MimicMotion (tile_size-based, not full-video length).
        if length <= 1:
            return torch.ones((length,), dtype=torch.float32, device=device)
        w = (torch.arange(length, dtype=torch.float32, device=device) + 0.5) * (2.0 / float(length))
        return torch.minimum(w, 2.0 - w)

    def _use_mimicmotion_tiling(self) -> bool:
        if not self.config.get("animate_mimicmotion_style", True):
            return False
        return int(self.target_frame_len) > int(self.config["target_video_length"])

    def _init_global_latent_shape(self):
        vae_stride_t = self.config["vae_stride"][0]
        self.global_latent_t = self.target_frame_len // vae_stride_t + 1
        self.global_latent_shape = [
            self.config.get("num_channels_latents", 16),
            self.global_latent_t + 1,
            self.latent_h,
            self.latent_w,
        ]
        self.tile_latent_len = self.input_info.latent_shape[1]

    @staticmethod
    def _num_latent_frames(num_pixel_frames: int, vae_stride_t: int) -> int:
        return (int(num_pixel_frames) - 1) // int(vae_stride_t) + 2

    def _latent_tile_size(self) -> int:
        return int(self.input_info.latent_shape[1])

    def _latent_overlap_frames(self) -> int:
        """MimicMotion tiling overlap in latent indices (refert_num is latent frames, not pixels)."""
        tile_size_latent = self._latent_tile_size()
        overlap = int(self.config.get("refert_num", 1))
        return min(max(overlap, 0), tile_size_latent - 1)

    def _build_mimicmotion_tile_indices(self, num_latent_frames: int) -> list[list[int]]:
        """Overlapping sliding windows in VAE latent time."""
        tile_size = self._latent_tile_size()
        tile_overlap = self._latent_overlap_frames()
        stride = tile_size - tile_overlap

        if num_latent_frames <= tile_size:
            return [list(range(num_latent_frames))]

        indices = [list(range(i, min(i + tile_size, num_latent_frames))) for i in range(0, num_latent_frames - tile_size + 1, stride)]
        if indices[-1][-1] < num_latent_frames - 1:
            indices.append(list(range(num_latent_frames - tile_size + 1, num_latent_frames)))
        return indices

    @staticmethod
    def _tile_uses_latent_anchor(tile_latent_indices: list[int], tile_idx: int) -> bool:
        return tile_idx > 0 and len(tile_latent_indices) > 1 and tile_latent_indices[0] == 0

    def _latent_tile_to_padded_pixel_indices(self, tile_latent_indices: list[int]) -> list[int]:
        """Map a latent-time tile to pixel frames for pose/face VAE encode (target_video_length frames)."""
        vae_stride_t = int(self.config["vae_stride"][0])
        tile_pixels = int(self.config["target_video_length"])
        start_pixel = int(tile_latent_indices[0]) * vae_stride_t
        return list(range(start_pixel, start_pixel + tile_pixels))

    def _latent_tile_to_source_pixel_indices(self, tile_latent_indices: list[int]) -> list[int]:
        padded = self._latent_tile_to_padded_pixel_indices(tile_latent_indices)
        return [self._reflect_index(p, self.real_frame_len) for p in padded]

    def _build_tile_pose_face_outputs(self, tile_latent_indices: list[int]):
        source_idxs = self._latent_tile_to_source_pixel_indices(tile_latent_indices)
        cond_np = self.pose_video_reader.get_batch(source_idxs).asnumpy()
        face_np = self.face_video_reader.get_batch(source_idxs).asnumpy()

        conditioning_pixel_values = torch.tensor(
            cond_np / 127.5 - 1,
            device="cuda",
            dtype=GET_DTYPE(),
        ).permute(3, 0, 1, 2)

        face_pixel_values = torch.tensor(
            face_np / 127.5 - 1,
            device="cuda",
            dtype=GET_DTYPE(),
        ).permute(0, 3, 1, 2)

        pose_latents = self.vae_encoder.encode(conditioning_pixel_values.unsqueeze(0))
        return pose_latents, face_pixel_values

    @staticmethod
    def _assemble_tile_encoder_output(shared, pose_latents, face_pixel_values):
        return {
            "clip_encoder_out": shared["clip_encoder_out"],
            "vae_encoder_out": shared["vae_encoder_out"],
            "pose_latents": pose_latents,
            "face_pixel_values": face_pixel_values,
        }

    def _build_mimic_shared_encoder_output(self):
        clip_encoder_out = self.run_image_encoder(self.refer_pixel_values)
        height, width = self.refer_images.shape[:2]
        refer_t_pixel_values = torch.zeros(
            3,
            self.config["refert_num"],
            height,
            width,
            device="cuda",
            dtype=GET_DTYPE(),
        )
        vae_encoder_out = self._build_vae_ref_encoder_out(refer_t_pixel_values, None, None)
        return {"clip_encoder_out": clip_encoder_out, "vae_encoder_out": vae_encoder_out}

    def _precompute_mimic_tile_encoder_cache(self):
        self.mask_reft_len = 0
        t0 = time.perf_counter()
        shared = self._build_mimic_shared_encoder_output()
        cache = []
        for tile_latent_indices in self.mimic_tile_indices:
            pose_latents, face_pixel_values = self._build_tile_pose_face_outputs(tile_latent_indices)
            cache.append(self._assemble_tile_encoder_output(shared, pose_latents, face_pixel_values))
        elapsed = time.perf_counter() - t0
        logger.info(f"Precomputed {len(cache)} tile encoder outputs in {elapsed:.2f}s")
        return cache

    def _build_tile_encoder_inputs(self, tile_latent_indices: list[int]):
        self.mask_reft_len = 0
        shared = self._build_mimic_shared_encoder_output()
        pose_latents, face_pixel_values = self._build_tile_pose_face_outputs(tile_latent_indices)
        return self._assemble_tile_encoder_output(shared, pose_latents, face_pixel_values)

    def get_i2v_mask(self, lat_t, lat_h, lat_w, mask_len=1, mask_pixel_values=None, device="cuda"):
        if mask_pixel_values is None:
            msk = torch.zeros(1, (lat_t - 1) * 4 + 1, lat_h, lat_w, dtype=GET_DTYPE(), device=device)
        else:
            msk = mask_pixel_values.clone()
        msk[:, :mask_len] = 1
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]
        return msk

    def padding_resize(
        self,
        img_ori,
        height=512,
        width=512,
        padding_color=(0, 0, 0),
        interpolation=cv2.INTER_LINEAR,
    ):
        ori_height = img_ori.shape[0]
        ori_width = img_ori.shape[1]
        channel = img_ori.shape[2]

        img_pad = np.zeros((height, width, channel))
        if channel == 1:
            img_pad[:, :, 0] = padding_color[0]
        else:
            img_pad[:, :, 0] = padding_color[0]
            img_pad[:, :, 1] = padding_color[1]
            img_pad[:, :, 2] = padding_color[2]

        if (ori_height / ori_width) > (height / width):
            new_width = int(height / ori_height * ori_width)
            img = cv2.resize(img_ori, (new_width, height), interpolation=interpolation)
            padding = int((width - new_width) / 2)
            if len(img.shape) == 2:
                img = img[:, :, np.newaxis]
            img_pad[:, padding : padding + new_width, :] = img
        else:
            new_height = int(width / ori_width * ori_height)
            img = cv2.resize(img_ori, (width, new_height), interpolation=interpolation)
            padding = int((height - new_height) / 2)
            if len(img.shape) == 2:
                img = img[:, :, np.newaxis]
            img_pad[padding : padding + new_height, :, :] = img

        img_pad = np.uint8(img_pad)

        return img_pad

    def prepare_source_for_replace(self, src_bg_path, src_mask_path):
        bg_video_reader = VideoReader(src_bg_path)
        bg_len = len(bg_video_reader)
        bg_idxs = list(range(bg_len))
        bg_images = bg_video_reader.get_batch(bg_idxs).asnumpy()

        mask_video_reader = VideoReader(src_mask_path)
        mask_len = len(mask_video_reader)
        mask_idxs = list(range(mask_len))
        mask_images = mask_video_reader.get_batch(mask_idxs).asnumpy()
        mask_images = mask_images[:, :, :, 0] / 255
        return bg_images, mask_images

    @ProfilingContext4DebugL2("Run Image Encoders")
    def run_image_encoders(
        self,
        conditioning_pixel_values,
        refer_t_pixel_values,
        bg_pixel_values,
        mask_pixel_values,
        face_pixel_values,
    ):
        clip_encoder_out = self.run_image_encoder(self.refer_pixel_values)
        vae_encoder_out, pose_latents = self.run_vae_encoder(
            conditioning_pixel_values,
            refer_t_pixel_values,
            bg_pixel_values,
            mask_pixel_values,
        )
        return {"image_encoder_output": {"clip_encoder_out": clip_encoder_out, "vae_encoder_out": vae_encoder_out, "pose_latents": pose_latents, "face_pixel_values": face_pixel_values}}

    def _build_vae_ref_encoder_out(self, refer_t_pixel_values, bg_pixel_values, mask_pixel_values):
        H, W = self.refer_pixel_values.shape[-2], self.refer_pixel_values.shape[-1]
        ref_latents = self.vae_encoder.encode(self.refer_pixel_values.unsqueeze(1).unsqueeze(0))  #  c t h w

        mask_ref = self.get_i2v_mask(1, self.latent_h, self.latent_w, 1)
        y_ref = torch.concat([mask_ref, ref_latents])

        if self.mask_reft_len > 0:
            if self.config["replace_flag"]:
                y_reft = self.vae_encoder.encode(
                    torch.concat(
                        [
                            refer_t_pixel_values.unsqueeze(2)[0, :, : self.mask_reft_len],
                            bg_pixel_values[:, self.mask_reft_len :],
                        ],
                        dim=1,
                    )
                    .to(AI_DEVICE)
                    .unsqueeze(0)
                )
                mask_pixel_values = 1 - mask_pixel_values
                mask_pixel_values = mask_pixel_values.permute(1, 0, 2, 3)
                mask_pixel_values = F.interpolate(mask_pixel_values, size=(H // 8, W // 8), mode="nearest")
                mask_pixel_values = mask_pixel_values[:, 0, :, :]

                msk_reft = self.get_i2v_mask(
                    self.latent_t,
                    self.latent_h,
                    self.latent_w,
                    self.mask_reft_len,
                    mask_pixel_values=mask_pixel_values.unsqueeze(0),
                )
            else:
                y_reft = self.vae_encoder.encode(
                    torch.concat(
                        [
                            torch.nn.functional.interpolate(
                                refer_t_pixel_values.unsqueeze(2)[0, :, : self.mask_reft_len].cpu(),
                                size=(H, W),
                                mode="bicubic",
                            ),
                            torch.zeros(3, self.config["target_video_length"] - self.mask_reft_len, H, W, dtype=GET_DTYPE()),
                        ],
                        dim=1,
                    )
                    .to(AI_DEVICE)
                    .unsqueeze(0)
                )
                msk_reft = self.get_i2v_mask(self.latent_t, self.latent_h, self.latent_w, self.mask_reft_len)
        else:
            if self.config["replace_flag"]:
                mask_pixel_values = 1 - mask_pixel_values
                mask_pixel_values = mask_pixel_values.permute(1, 0, 2, 3)
                mask_pixel_values = F.interpolate(mask_pixel_values, size=(H // 8, W // 8), mode="nearest")
                mask_pixel_values = mask_pixel_values[:, 0, :, :]
                y_reft = self.vae_encoder.encode(bg_pixel_values.unsqueeze(0))
                msk_reft = self.get_i2v_mask(
                    self.latent_t,
                    self.latent_h,
                    self.latent_w,
                    self.mask_reft_len,
                    mask_pixel_values=mask_pixel_values.unsqueeze(0),
                )
            else:
                y_reft = self.vae_encoder.encode(torch.zeros(1, 3, self.config["target_video_length"] - self.mask_reft_len, H, W, dtype=GET_DTYPE(), device="cuda"))
                msk_reft = self.get_i2v_mask(self.latent_t, self.latent_h, self.latent_w, self.mask_reft_len)

        y_reft = torch.concat([msk_reft, y_reft])
        return torch.concat([y_ref, y_reft], dim=1)

    @ProfilingContext4DebugL1(
        "Run VAE Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
        metrics_labels=["WanAnimateRunner"],
    )
    def run_vae_encoder(
        self,
        conditioning_pixel_values,
        refer_t_pixel_values,
        bg_pixel_values,
        mask_pixel_values,
    ):
        pose_latents = self.vae_encoder.encode(conditioning_pixel_values.unsqueeze(0))  #  c t h w
        vae_encoder_out = self._build_vae_ref_encoder_out(refer_t_pixel_values, bg_pixel_values, mask_pixel_values)
        return vae_encoder_out, pose_latents

    def prepare_input(self):
        if VideoReader is None:
            raise ImportError("decord is required for animate model (VideoReader). Please install decord.")

        src_pose_path = self.input_info.src_pose_path
        src_face_path = self.input_info.src_face_path
        src_ref_path = self.input_info.src_ref_images

        # Keep readers open and stream segments instead of loading the whole video into RAM.
        self.pose_video_reader = VideoReader(src_pose_path)
        self.face_video_reader = VideoReader(src_face_path)

        pose_len = len(self.pose_video_reader)
        face_len = len(self.face_video_reader)
        if pose_len != face_len:
            logger.warning(f"pose/face length mismatch: pose={pose_len}, face={face_len}. Using min length.")
        self.real_frame_len = int(min(pose_len, face_len))

        # Read just one frame to set the conditioning resolution and to pad/resize the reference.
        first_cond = self.pose_video_reader.get_batch([0]).asnumpy()[0]
        height, width = first_cond.shape[:2]
        self.refer_images = cv2.imread(src_ref_path)[..., ::-1]
        self.refer_images = self.padding_resize(self.refer_images, height=height, width=width)

        self.refer_pixel_values = torch.tensor(self.refer_images / 127.5 - 1, dtype=GET_DTYPE(), device="cuda").permute(2, 0, 1)  # chw
        self.latent_t = self.config["target_video_length"] // self.config["vae_stride"][0] + 1
        self.latent_h = self.refer_pixel_values.shape[-2] // self.config["vae_stride"][1]
        self.latent_w = self.refer_pixel_values.shape[-1] // self.config["vae_stride"][2]
        self.input_info.latent_shape = [self.config.get("num_channels_latents", 16), self.latent_t + 1, self.latent_h, self.latent_w]

        self.target_frame_len = self.get_valid_len(
            self.real_frame_len,
            self.config["target_video_length"],
            overlap=self.config["refert_num"] if "refert_num" in self.config else 1,
        )
        logger.info("real frames: {} target frames: {}".format(self.real_frame_len, self.target_frame_len))

        if self.config["replace_flag"] if "replace_flag" in self.config else False:
            src_bg_path = self.input_info.src_bg_path
            src_mask_path = self.input_info.src_mask_path
            self.bg_images, self.mask_images = self.prepare_source_for_replace(src_bg_path, src_mask_path)
            self.bg_images = self.inputs_padding(self.bg_images, self.target_frame_len)
            self.mask_images = self.inputs_padding(self.mask_images, self.target_frame_len)

    def get_video_segment_num(self):
        total_frames = int(self.target_frame_len)
        self.move_frames = self.config["target_video_length"] - self.config["refert_num"]
        if self._use_mimicmotion_tiling():
            vae_stride_t = int(self.config["vae_stride"][0])
            num_latent_frames = self._num_latent_frames(total_frames, vae_stride_t)
            self.mimic_tile_indices = self._build_mimicmotion_tile_indices(num_latent_frames)
            self.video_segment_num = len(self.mimic_tile_indices)
            tile_size_latent = self._latent_tile_size()
            overlap_latent = self._latent_overlap_frames()
            logger.info(
                "MimicMotion tiling (latent): {} tiles, tile_size_latent={}, overlap_latent={}, stride_latent={}".format(
                    self.video_segment_num,
                    tile_size_latent,
                    overlap_latent,
                    tile_size_latent - overlap_latent,
                )
            )
        elif total_frames <= self.config["target_video_length"]:
            self.video_segment_num = 1
        else:
            self.video_segment_num = 1 + (total_frames - self.config["target_video_length"] + self.move_frames - 1) // self.move_frames

    def init_run(self):
        self.all_out_frames = []
        self.prepare_input()
        self.get_video_segment_num()

        if self._use_mimicmotion_tiling():
            self._init_global_latent_shape()
            if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
                self.model = self.load_transformer()
                self.model.set_scheduler(self.scheduler)
            return

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.model = self.load_transformer()
            self.model.set_scheduler(self.scheduler)

        self.model.scheduler.prepare(
            seed=self.input_info.seed,
            latent_shape=self.input_info.latent_shape,
            image_encoder_output=self.inputs.get("image_encoder_output"),
        )

    @ProfilingContext4DebugL1(
        "Run VAE Decoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_decode_duration,
        metrics_labels=["WanAnimateRunner"],
    )
    def run_vae_decoder(self, latents):
        if (self.config["lazy_load"] if "lazy_load" in self.config else False) or (self.config["unload_modules"] if "unload_modules" in self.config else False):
            self.vae_decoder = self.load_vae_decoder()
        images = self.vae_decoder.decode(latents[:, 1:].to(GET_DTYPE()))
        if (self.config["lazy_load"] if "lazy_load" in self.config else False) or (self.config["unload_modules"] if "unload_modules" in self.config else False):
            del self.vae_decoder
            torch.cuda.empty_cache()
            gc.collect()
        return images

    @ProfilingContext4DebugL1(
        "Init run segment",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_init_run_segment_duration,
        metrics_labels=["WanAnimateRunner"],
    )
    def init_run_segment(self, segment_idx):
        start = segment_idx * self.move_frames
        end = start + self.config["target_video_length"]
        if start == 0:
            self.mask_reft_len = 0
        else:
            self.mask_reft_len = self.config["refert_num"]

        idxs = self._get_segment_frame_indices(start, end)
        cond_np = self._read_pose_frames(idxs)
        face_np = self._read_face_frames(idxs)

        conditioning_pixel_values = torch.tensor(
            cond_np / 127.5 - 1,
            device="cuda",
            dtype=GET_DTYPE(),
        ).permute(3, 0, 1, 2)  # c t h w

        face_pixel_values = torch.tensor(
            face_np / 127.5 - 1,
            device="cuda",
            dtype=GET_DTYPE(),
        ).permute(0, 3, 1, 2)  # thwc->tchw

        if start == 0:
            height, width = self.refer_images.shape[:2]
            refer_t_pixel_values = torch.zeros(
                3,
                self.config["refert_num"],
                height,
                width,
                device="cuda",
                dtype=GET_DTYPE(),
            )  # c t h w
        else:
            refer_t_pixel_values = self.gen_video[0, :, -self.config["refert_num"] :].transpose(0, 1).clone().detach().to(AI_DEVICE)  # c t h w

        bg_pixel_values, mask_pixel_values = None, None
        if self.config["replace_flag"] if "replace_flag" in self.config else False:
            bg_pixel_values = torch.tensor(
                np.stack(self.bg_images[start:end]) / 127.5 - 1,
                device="cuda",
                dtype=GET_DTYPE(),
            ).permute(3, 0, 1, 2)  # c t h w,

            mask_pixel_values = torch.tensor(
                np.stack(self.mask_images[start:end])[:, :, :, None],
                device="cuda",
                dtype=GET_DTYPE(),
            ).permute(3, 0, 1, 2)  # c t h w,

        self.inputs.update(
            self.run_image_encoders(
                conditioning_pixel_values,
                refer_t_pixel_values,
                bg_pixel_values,
                mask_pixel_values,
                face_pixel_values,
            )
        )

        if start != 0:
            self.model.scheduler.reset(self.input_info.seed, self.input_info.latent_shape)

    def end_run_segment(self, segment_idx):
        if segment_idx != 0:
            self.gen_video = self.gen_video[:, :, self.config["refert_num"] :]
        self.all_out_frames.append(self.gen_video.cpu())

    def process_images_after_vae_decoder(self):
        if self.gen_video_final is None:
            self.gen_video_final = torch.cat(self.all_out_frames, dim=2)[:, :, : self.real_frame_len]
            del self.all_out_frames
            gc.collect()
        super().process_images_after_vae_decoder()

    def _run_main_mimicmotion_style(self):
        """
        MimicMotion-style long-video inference:
        - One global latent timeline
        - Per denoising step: run all temporal tiles, blend noise_pred with triangular weights
        - One scheduler.step on the full latent tensor
        """
        text_encoder_output = self.inputs["text_encoder_output"]
        infer_steps = self.model.scheduler.infer_steps
        scheduler = self.model.scheduler
        mimic_t0 = time.perf_counter()

        scheduler.prepare(
            seed=self.input_info.seed,
            latent_shape=self.global_latent_shape,
            image_encoder_output=None,
        )
        self.model.set_scheduler(scheduler)
        global_latents = scheduler.latents
        device = global_latents.device

        precompute_t0 = time.perf_counter()
        self.mimic_tile_encoder_cache = self._precompute_mimic_tile_encoder_cache()
        precompute_time = time.perf_counter() - precompute_t0

        denoise_t0 = time.perf_counter()
        for step_index in range(infer_steps):
            logger.info(f"==> MimicMotion tiled step {step_index + 1} / {infer_steps}")
            noise_pred_acc = torch.zeros_like(global_latents, dtype=torch.float32)
            noise_pred_cnt = torch.zeros(global_latents.shape[1], dtype=torch.float32, device=device)

            for tile_idx, tile_latent_indices in enumerate(self.mimic_tile_indices):
                image_encoder_output = self.mimic_tile_encoder_cache[tile_idx]
                lat_start = int(tile_latent_indices[0])
                lat_end = min(lat_start + self.tile_latent_len, global_latents.shape[1])
                lat_start = max(0, lat_end - self.tile_latent_len)

                scheduler.latents = global_latents[:, lat_start:lat_end].clone()
                scheduler.step_pre(step_index=step_index)
                self.model.set_scheduler(scheduler)
                self.model.infer(
                    {
                        "text_encoder_output": text_encoder_output,
                        "image_encoder_output": image_encoder_output,
                    }
                )

                noise_tile = scheduler.noise_pred
                if isinstance(noise_tile, (list, tuple)):
                    noise_tile = noise_tile[0]
                noise_tile = noise_tile.to(dtype=torch.float32)
                if lat_start > 0:
                    noise_tile = noise_tile[:, 1:]
                    lat_start += 1

                tile_len = min(noise_tile.shape[1], lat_end - lat_start)
                weights = self._temporal_blend_weights(tile_len, device)
                noise_pred_acc[:, lat_start : lat_start + tile_len] += noise_tile[:, :tile_len] * weights.view(1, -1, 1, 1)
                noise_pred_cnt[lat_start : lat_start + tile_len] += weights

            scheduler.latents = global_latents
            noise_pred_cnt = torch.clamp(noise_pred_cnt, min=1e-6)
            scheduler.noise_pred = noise_pred_acc / noise_pred_cnt.view(1, -1, 1, 1)
            scheduler.step_post()
            global_latents = scheduler.latents
        denoise_time = time.perf_counter() - denoise_t0

        del self.mimic_tile_encoder_cache
        decode_t0 = time.perf_counter()
        self.gen_video = self.run_vae_decoder(global_latents)
        decode_time = time.perf_counter() - decode_t0
        mimic_total_time = time.perf_counter() - mimic_t0
        num_tiles = len(self.mimic_tile_indices)
        logger.info(
            "MimicMotion inference timing: precompute={:.2f}s, denoise={:.2f}s ({} steps x {} tiles), "
            "vae_decode={:.2f}s, total={:.2f}s".format(
                precompute_time, denoise_time, infer_steps, num_tiles, decode_time, mimic_total_time
            )
        )
        if self.gen_video.dim() == 5:
            self.gen_video_final = self.gen_video[:, :, : self.real_frame_len]
        else:
            self.gen_video_final = self.gen_video[:, : self.real_frame_len].unsqueeze(0)
        return self.process_images_after_vae_decoder()

    @ProfilingContext4DebugL2("Run DiT")
    def run_main(self):
        total_t0 = time.perf_counter()
        self.init_run()
        use_mimicmotion_style = self._use_mimicmotion_tiling()
        if use_mimicmotion_style:
            logger.info("Using MimicMotion-style tiled denoising (global latent + in-step noise blend).")
            gen_video_final = self._run_main_mimicmotion_style()
            self.end_run()
            total_time = time.perf_counter() - total_t0
            logger.info(
                "Total video generation time: {:.2f}s ({} frames, {:.2f} fps)".format(
                    total_time, self.real_frame_len, self.real_frame_len / total_time if total_time > 0 else 0.0
                )
            )
            return gen_video_final

        # Default segment-wise animate path (unchanged behavior for short videos or when disabled).
        for segment_idx in range(self.video_segment_num):
            logger.info(f"🔄 start segment {segment_idx + 1}/{self.video_segment_num}")
            with ProfilingContext4DebugL1(
                f"segment end2end {segment_idx + 1}/{self.video_segment_num}",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_segments_end2end_duration,
                metrics_labels=["WanAnimateRunner"],
            ):
                self.check_stop()
                self.init_run_segment(segment_idx)
                latents = self.run_segment(segment_idx)
                self.gen_video = self.run_vae_decoder(latents)
                self.end_run_segment(segment_idx)
        gen_video_final = self.process_images_after_vae_decoder()
        self.end_run()
        total_time = time.perf_counter() - total_t0
        logger.info(
            "Total video generation time: {:.2f}s ({} frames, {:.2f} fps)".format(
                total_time, self.real_frame_len, self.real_frame_len / total_time if total_time > 0 else 0.0
            )
        )
        return gen_video_final

    @ProfilingContext4DebugL1(
        "Run Image Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_img_encode_duration,
        metrics_labels=["WanAnimateRunner"],
    )
    def run_image_encoder(self, img):  # CHW
        if (self.config["lazy_load"] if "lazy_load" in self.config else False) or (self.config["unload_modules"] if "unload_modules" in self.config else False):
            self.image_encoder = self.load_image_encoder()
        clip_encoder_out = self.image_encoder.visual([img.unsqueeze(0)]).squeeze(0).to(GET_DTYPE())
        if (self.config["lazy_load"] if "lazy_load" in self.config else False) or (self.config["unload_modules"] if "unload_modules" in self.config else False):
            del self.image_encoder
            torch.cuda.empty_cache()
            gc.collect()
        return clip_encoder_out

    def load_transformer(self):
        wan_model_kwargs = {"model_path": self.config["model_path"], "config": self.config, "device": self.init_device}
        lora_configs = self.config.get("lora_configs")
        if not lora_configs:
            model = WanAnimateModel(**wan_model_kwargs)
        else:
            model = build_wan_model_with_lora(WanAnimateModel, self.config, wan_model_kwargs, lora_configs, model_type="wan2.1")
        motion_encoder, face_encoder = self.load_encoders()
        model.set_animate_encoders(motion_encoder, face_encoder)
        return model

    def load_encoders(self):
        motion_encoder = Generator(size=512, style_dim=512, motion_dim=20).eval().requires_grad_(False).to(GET_DTYPE()).to(AI_DEVICE)
        face_encoder = FaceEncoder(in_dim=512, hidden_dim=5120, num_heads=4).eval().requires_grad_(False).to(GET_DTYPE()).to(AI_DEVICE)
        motion_weight_dict = remove_substrings_from_keys(load_weights(self.config["model_path"], include_keys=["motion_encoder"]), "motion_encoder.")
        face_weight_dict = remove_substrings_from_keys(load_weights(self.config["model_path"], include_keys=["face_encoder"]), "face_encoder.")
        motion_encoder.load_state_dict(motion_weight_dict)
        face_encoder.load_state_dict(face_weight_dict)
        return motion_encoder, face_encoder
