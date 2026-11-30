import unittest
from unittest.mock import patch

import numpy as np
import torch

from octo.model.components.block_transformer_pt import (
    AttentionRule,
    BlockTransformerPt,
    TimestepGroupPt,
)
from octo.model.goal_inputs_pt import (
    make_language_pad_mask,
    prepare_goal_inputs,
)
from octo.utils.train_utils_pt import get_default_device


def make_block_transformer():
    block = BlockTransformerPt.__new__(BlockTransformerPt)
    torch.nn.Module.__init__(block)
    block.enforce_causal = False
    block.use_correct_attention = True
    block.attention_mask = None
    block.attention_mask_signature = None
    return block


def make_timestep_group(horizon, attention_rule=AttentionRule.CAUSAL):
    tokens = torch.zeros((1, horizon, 1, 4))
    mask = torch.ones((1, horizon, 1), dtype=torch.bool)
    return TimestepGroupPt(tokens, mask, "obs", {"obs": attention_rule})


class XpuSupportTests(unittest.TestCase):
    def test_default_device_preserves_cuda_priority(self):
        with patch(
            "octo.utils.train_utils_pt.torch.cuda.is_available",
            return_value=True,
        ), patch(
            "octo.utils.train_utils_pt.torch.xpu.is_available",
            return_value=True,
        ) as xpu_available:
            self.assertEqual(get_default_device(), torch.device("cuda"))
            xpu_available.assert_not_called()

    def test_default_device_uses_xpu_when_cuda_is_unavailable(self):
        with patch(
            "octo.utils.train_utils_pt.torch.cuda.is_available",
            return_value=False,
        ), patch(
            "octo.utils.train_utils_pt.torch.xpu.is_available",
            return_value=True,
        ):
            self.assertEqual(get_default_device(), torch.device("xpu"))

    def test_default_device_falls_back_to_cpu(self):
        with patch(
            "octo.utils.train_utils_pt.torch.cuda.is_available",
            return_value=False,
        ), patch(
            "octo.utils.train_utils_pt.torch.xpu.is_available",
            return_value=False,
        ):
            self.assertEqual(get_default_device(), torch.device("cpu"))

    def test_attention_mask_cache_is_rebuilt_for_new_rollout_window(self):
        block = make_block_transformer()

        one_step = block.generate_attention_mask(
            [], [make_timestep_group(1)], save_attention_mask=True
        )
        two_steps = block.generate_attention_mask(
            [], [make_timestep_group(2)], save_attention_mask=True
        )

        self.assertEqual(one_step.shape, (1, 1, 1, 1))
        self.assertEqual(two_steps.shape, (1, 1, 2, 2))
        self.assertIsNotNone(block.attention_mask)
        self.assertEqual(block.attention_mask.shape, (2, 2))

    def test_attention_mask_never_returns_fully_masked_rows(self):
        block = make_block_transformer()
        mask = block.generate_attention_mask(
            [],
            [make_timestep_group(2, AttentionRule.NEVER)],
            save_attention_mask=True,
        )

        self.assertTrue(mask.any(dim=-1).all().item())
        self.assertTrue(mask[0, 0].diagonal().all().item())

    def test_goal_images_and_masks_use_encoder_input_conventions(self):
        def to_tensor(image):
            tensor = torch.as_tensor(image)
            if tensor.dtype == torch.uint8:
                tensor = tensor.float() / 255
            return tensor.permute(2, 0, 1)

        image = np.full((2, 2, 3), 0.25, dtype=np.float32)
        images, pad_masks = prepare_goal_inputs(
            {"image_primary": [image]}, to_tensor, torch.device("cpu")
        )

        torch.testing.assert_close(
            images["image_primary"],
            torch.full((1, 3, 2, 2), 63.75),
        )
        self.assertEqual(pad_masks["image_primary"].dtype, torch.bool)
        self.assertTrue(pad_masks["image_primary"].all().item())

    def test_language_pad_mask_is_boolean_torch_tensor(self):
        language_mask = make_language_pad_mask(
            2, torch.device("cpu"), has_language=False
        )

        self.assertIsInstance(language_mask, torch.Tensor)
        self.assertEqual(language_mask.dtype, torch.bool)
        self.assertEqual(language_mask.shape, (2,))
        self.assertFalse(language_mask.any().item())


if __name__ == "__main__":
    unittest.main()
