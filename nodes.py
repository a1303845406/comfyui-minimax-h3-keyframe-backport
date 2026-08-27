"""MiniMax H3 arbitrary still-image keyframes for ComfyUI 0.33.1.

ComfyUI 0.33.1 can carry H3 keyframe latents in conditioning, but its
PackedLayout rejects every anchor except the first and last frame. This module
backports the later layout rule without modifying ComfyUI core files, then
exposes a narrowly scoped image-guide node.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence

import comfy.ldm.minimax.model as minimax_model
import comfy.utils
import node_helpers


LOGGER = logging.getLogger(__name__)
PATCH_MARKER = "dsh_minimax_h3_middle_keyframe_v1"
MAX_GUIDES = 16


def _install_v0331_layout_backport() -> str:
    """Patch only the 0.33.1 first/last-only PackedLayout implementation."""

    layout_class = minimax_model.PackedLayout
    original_init = layout_class.__init__

    if getattr(original_init, "_dsh_h3_middle_keyframe_backport", False):
        return "already-installed"

    parameters = inspect.signature(original_init).parameters
    if "frame_count" not in parameters:
        # Newer ComfyUI releases calculate arbitrary guide positions natively.
        return "native-layout"

    frame_rescale = float(getattr(minimax_model, "FRAME_RESCALE", 5.0 / 3.0))

    def patched_init(
        self,
        text_len,
        latent_t,
        latent_h,
        latent_w,
        audio_t,
        keyframes=None,
        refs=None,
        frame_count=None,
    ):
        guides = list(keyframes or ())
        owns_middle_guides = any(kf.get(PATCH_MARKER) for kf in guides)

        if not owns_middle_guides:
            return original_init(
                self,
                text_len,
                latent_t,
                latent_h,
                latent_w,
                audio_t,
                keyframes=keyframes,
                refs=refs,
                frame_count=frame_count,
            )

        if refs:
            raise ValueError(
                "MiniMax H3 0.33.1 cannot safely combine Ref2VA references "
                "with backported middle keyframes. Use MiniMaxH3ImageToVideo only."
            )
        if frame_count is None:
            raise ValueError("MiniMax H3 keyframe conditioning is missing frame_count")

        resolved_indices = []
        proxy_guides = []
        for guide in guides:
            index = int(guide["resolved_frame_index"])
            if index < 0 or index >= int(frame_count):
                raise ValueError(
                    f"MiniMax H3 guide frame {index} is outside 0..{int(frame_count) - 1}"
                )
            resolved_indices.append(index)
            proxy = dict(guide)
            # Let the 0.33.1 implementation allocate the correct condition rows.
            # Their temporal coordinates are replaced immediately afterwards.
            proxy["resolved_frame_index"] = 0
            proxy_guides.append(proxy)

        original_init(
            self,
            text_len,
            latent_t,
            latent_h,
            latent_w,
            audio_t,
            keyframes=proxy_guides,
            refs=None,
            frame_count=frame_count,
        )

        condition_segments = [segment for segment in self.segments if segment[2] == "cond"]
        if len(condition_segments) != len(resolved_indices):
            raise RuntimeError(
                "MiniMax H3 layout produced an unexpected number of condition segments"
            )

        for (start, stop, _kind), frame_index in zip(
            condition_segments, resolved_indices, strict=True
        ):
            self.position_ids[start:stop, 0] = (
                float(text_len) + frame_rescale * frame_index
            )

    patched_init._dsh_h3_middle_keyframe_backport = True
    patched_init._dsh_h3_original_init = original_init
    layout_class.__init__ = patched_init
    LOGGER.info("Installed MiniMax H3 middle-keyframe layout backport for ComfyUI 0.33.1")
    return "backported-layout"


LAYOUT_MODE = _install_v0331_layout_backport()


def _conditioning_metadata(conditioning) -> Mapping:
    if not isinstance(conditioning, Sequence) or not conditioning:
        raise ValueError("positive must be a non-empty ComfyUI CONDITIONING value")
    entry = conditioning[0]
    if not isinstance(entry, Sequence) or len(entry) < 2 or not isinstance(entry[1], Mapping):
        raise ValueError("positive does not contain MiniMax H3 conditioning metadata")
    return entry[1]


def _h3_video_stream(latent):
    if not isinstance(latent, Mapping) or "samples" not in latent:
        raise ValueError("latent must come from MiniMaxH3ImageToVideo")
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("latent is not a MiniMax H3 audio-video NestedTensor")
    streams = getattr(samples, "tensors", None)
    if streams is None:
        streams = samples.unbind()
    if len(streams) != 2:
        raise ValueError("MiniMax H3 latent must contain video and audio streams")
    video = streams[0]
    if len(video.shape) != 5 or int(video.shape[1]) != 24:
        raise ValueError("latent video stream is not a 24-channel MiniMax H3 latent")
    return video


def _frame_count(metadata: Mapping, video) -> int:
    value = metadata.get("minimax_frame_count")
    if value is not None:
        return int(value)

    # In H3, pixel-frame counts lie on 17k+5 while the video latent has 5k+2
    # temporal tokens. This inverse is used only when a newer base node omits
    # minimax_frame_count from conditioning.
    latent_t = int(video.shape[2])
    if latent_t < 2 or (latent_t - 2) % 5:
        raise ValueError("cannot derive an H3 frame count from this latent shape")
    return ((latent_t - 2) // 5) * 17 + 5


class MiniMaxH3AddImageGuideBackport:
    """Attach one still-image keyframe to a MiniMax H3 I2V timeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "MiniMaxH3ImageToVideo 的 positive 输出；多个节点按时间顺序串联。"},
                ),
                "latent": (
                    "LATENT",
                    {"tooltip": "同一个 MiniMaxH3ImageToVideo 的 latent 输出。"},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "minimax_h3_video_vae，与基础 H3 节点使用同一个。"},
                ),
                "image": (
                    "IMAGE",
                    {"tooltip": "在 frame_idx 锚定的单张关键帧；只使用批次中的第一张。"},
                ),
                "frame_idx": (
                    "INT",
                    {
                        "default": 72,
                        "min": -9999,
                        "max": 9999,
                        "step": 1,
                        "tooltip": "24 FPS 像素帧号；负数从视频末尾倒数。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "add_image_guide"
    CATEGORY = "model/conditioning/minimax"
    DESCRIPTION = (
        "ComfyUI 0.33.1 兼容节点：把单张图片锚定到 MiniMax H3 的任意时间帧。"
        "仅用于 MiniMaxH3ImageToVideo，不要与 LTXVAddGuide 或 Ref2VA 混用。"
    )

    def add_image_guide(self, positive, latent, vae, image, frame_idx):
        metadata = _conditioning_metadata(positive)
        if metadata.get("minimax_refs"):
            raise ValueError(
                "ComfyUI 0.33.1 does not safely combine Ref2VA references with "
                "middle keyframes; use MiniMaxH3ImageToVideo conditioning"
            )

        video = _h3_video_stream(latent)
        total_frames = _frame_count(metadata, video)
        resolved = int(frame_idx)
        if resolved < 0:
            resolved += total_frames
        if resolved < 0 or resolved >= total_frames:
            raise ValueError(
                f"frame_idx {frame_idx} resolves outside 0..{total_frames - 1}"
            )

        if image is None or len(image.shape) != 4 or int(image.shape[0]) < 1:
            raise ValueError("image must be a non-empty ComfyUI IMAGE batch [B,H,W,C]")

        existing = list(metadata.get("minimax_keyframes") or ())
        if len(existing) >= MAX_GUIDES:
            raise ValueError(f"at most {MAX_GUIDES} MiniMax H3 keyframes are supported")
        occupied = {int(item["resolved_frame_index"]) for item in existing}
        if resolved in occupied:
            raise ValueError(
                f"frame {resolved} already has a MiniMax H3 keyframe; remove the duplicate"
            )

        height = int(video.shape[3]) * 16
        width = int(video.shape[4]) * 16
        pixels = image[:1, ..., :3].movedim(-1, 1)
        pixels = comfy.utils.common_upscale(pixels, width, height, "lanczos", "center")
        pixels = pixels.movedim(1, -1)

        guide = {
            "resolved_frame_index": resolved,
            "latent": vae.encode(pixels),
            PATCH_MARKER: True,
        }
        keyframes = sorted(
            [*existing, guide], key=lambda item: int(item["resolved_frame_index"])
        )
        values = {
            "minimax_keyframes": keyframes,
            "minimax_frame_count": total_frames,
        }
        return (node_helpers.conditioning_set_values(positive, values),)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3AddImageGuideBackport": MiniMaxH3AddImageGuideBackport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3AddImageGuideBackport": "MiniMax H3 中间关键帧（0.33.1兼容）",
}

