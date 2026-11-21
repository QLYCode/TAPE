"""Backbone construction with explicit, dependency-friendly imports."""

from __future__ import annotations

import torch.nn as nn


def build_model(name: str, in_channels: int, num_classes: int) -> nn.Module:
    name = name.lower()
    if name == "unet":
        from .unet import UNet

        return UNet(in_chns=in_channels, class_num=num_classes).cuda()
    if name in {"umamba", "umamba_bot"}:
        try:
            from .umamba import create_umamba_bot_2d
        except ImportError as error:
            raise ImportError(
                "UMamba requires mamba-ssm, causal-conv1d, and "
                "dynamic-network-architectures. See requirements.txt."
            ) from error
        return create_umamba_bot_2d(
            in_channels=in_channels,
            num_classes=num_classes,
            deep_supervision=False,
        ).cuda()
    raise ValueError(f"Unsupported backbone: {name!r}")


# Compatibility with the original training loop.
def net_factory(net_type="umamba", in_chns=1, class_num=9):
    return build_model(net_type, in_chns, class_num)

