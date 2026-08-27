from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


class FakePackedLayout:
    """The relevant first/last-only behavior from ComfyUI v0.33.1."""

    def __init__(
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
        frame_rows = latent_h * latent_w
        segments = [("text", text_len)]
        positions = [torch.zeros((text_len, 3), dtype=torch.float64)]
        row = text_len
        for keyframe in keyframes or ():
            index = keyframe["resolved_frame_index"]
            if index == 0:
                cond_t = float(text_len)
            elif frame_count is not None and index == frame_count - 1:
                cond_t = float(text_len) + latent_t * (5.0 / 3.0)
            else:
                raise ValueError("only first/last keyframe anchors are supported")
            position = torch.zeros((frame_rows, 3), dtype=torch.float64)
            position[:, 0] = cond_t
            segments.append(("cond", frame_rows))
            positions.append(position)
            row += frame_rows
        self.segments = []
        offset = 0
        for kind, count in segments:
            self.segments.append((offset, offset + count, kind))
            offset += count
        self.position_ids = torch.cat(positions)


class FakeNestedTensor:
    is_nested = True

    def __init__(self, video, audio):
        self.tensors = (video, audio)


class FakeVAE:
    def __init__(self):
        self.encoded_shapes = []

    def encode(self, pixels):
        self.encoded_shapes.append(tuple(pixels.shape))
        return torch.zeros((1, 24, 1, pixels.shape[1] // 16, pixels.shape[2] // 16))


def load_nodes_module():
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy_ldm = types.ModuleType("comfy.ldm")
    comfy_ldm.__path__ = []
    comfy_minimax = types.ModuleType("comfy.ldm.minimax")
    comfy_minimax.__path__ = []
    model = types.ModuleType("comfy.ldm.minimax.model")
    model.PackedLayout = FakePackedLayout
    model.FRAME_RESCALE = 5.0 / 3.0
    utils = types.ModuleType("comfy.utils")

    def common_upscale(samples, width, height, method, crop):
        assert method == "lanczos"
        assert crop == "center"
        return torch.nn.functional.interpolate(
            samples, size=(height, width), mode="bilinear", align_corners=False
        )

    utils.common_upscale = common_upscale
    comfy.ldm = comfy_ldm
    comfy.utils = utils
    comfy_ldm.minimax = comfy_minimax
    comfy_minimax.model = model

    node_helpers = types.ModuleType("node_helpers")

    def conditioning_set_values(conditioning, values):
        return [[entry[0], {**entry[1], **values}] for entry in conditioning]

    node_helpers.conditioning_set_values = conditioning_set_values

    modules = {
        "comfy": comfy,
        "comfy.ldm": comfy_ldm,
        "comfy.ldm.minimax": comfy_minimax,
        "comfy.ldm.minimax.model": model,
        "comfy.utils": utils,
        "node_helpers": node_helpers,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        spec = importlib.util.spec_from_file_location("h3_backport_nodes", ROOT / "nodes.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module, previous
    except Exception:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        raise


MODULE, PREVIOUS_MODULES = load_nodes_module()


class BackportNodeTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.MiniMaxH3AddImageGuideBackport()
        self.video = torch.zeros((1, 24, 72, 2, 1))
        self.audio = torch.zeros((1, 32, 2, 405))
        self.latent = {"samples": FakeNestedTensor(self.video, self.audio)}
        self.first_latent = torch.zeros((1, 24, 1, 2, 1))
        self.positive = [[
            torch.zeros((1, 2, 3)),
            {
                "minimax_keyframes": [
                    {"resolved_frame_index": 0, "latent": self.first_latent}
                ],
                "minimax_frame_count": 243,
            },
        ]]
        self.image = torch.zeros((1, 18, 10, 3))
        self.vae = FakeVAE()

    def test_adds_and_sorts_middle_keyframe(self):
        (result,) = self.node.add_image_guide(
            self.positive, self.latent, self.vae, self.image, 120
        )
        frames = [
            item["resolved_frame_index"]
            for item in result[0][1]["minimax_keyframes"]
        ]
        self.assertEqual(frames, [0, 120])
        self.assertEqual(self.vae.encoded_shapes, [(1, 32, 16, 3)])

    def test_negative_frame_is_resolved(self):
        (result,) = self.node.add_image_guide(
            self.positive, self.latent, self.vae, self.image, -1
        )
        self.assertEqual(
            result[0][1]["minimax_keyframes"][-1]["resolved_frame_index"], 242
        )

    def test_duplicate_and_out_of_range_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "already has"):
            self.node.add_image_guide(
                self.positive, self.latent, self.vae, self.image, 0
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            self.node.add_image_guide(
                self.positive, self.latent, self.vae, self.image, 243
            )

    def test_ref2va_mix_is_rejected(self):
        positive = [[
            self.positive[0][0],
            {**self.positive[0][1], "minimax_refs": [{"kind": "image"}]},
        ]]
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            self.node.add_image_guide(
                positive, self.latent, self.vae, self.image, 72
            )

    def test_layout_patch_positions_middle_frame(self):
        (result,) = self.node.add_image_guide(
            self.positive, self.latent, self.vae, self.image, 120
        )
        keyframes = result[0][1]["minimax_keyframes"]
        layout = FakePackedLayout(
            text_len=10,
            latent_t=72,
            latent_h=2,
            latent_w=1,
            audio_t=405,
            keyframes=keyframes,
            frame_count=243,
        )
        cond_segments = [segment for segment in layout.segments if segment[2] == "cond"]
        first_start = cond_segments[0][0]
        middle_start = cond_segments[1][0]
        self.assertAlmostEqual(layout.position_ids[first_start, 0].item(), 10.0)
        self.assertAlmostEqual(
            layout.position_ids[middle_start, 0].item(), 10.0 + (5.0 / 3.0) * 120
        )


if __name__ == "__main__":
    unittest.main()

