from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch


def prepare_goal_inputs(
    goals: Mapping[str, Sequence[Any]],
    to_tensor: Callable[[Any], torch.Tensor],
    device: torch.device | str | None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Convert goal images to the pixel-value range expected by image encoders."""
    images = {
        key: torch.stack(
            [to_tensor(image).to(device) * 255 for image in goal], dim=0
        )
        for key, goal in goals.items()
    }
    pad_masks = {
        key: torch.ones(value.shape[:1], dtype=torch.bool, device=device)
        for key, value in images.items()
    }
    return images, pad_masks


def make_language_pad_mask(
    batch_size: int,
    device: torch.device | str | None,
    has_language: bool,
) -> torch.Tensor:
    return torch.full(
        (batch_size,), has_language, dtype=torch.bool, device=device
    )
