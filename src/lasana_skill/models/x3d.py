"""X3D feature backbone for distillation."""

import torch
from torch import nn


class X3D(nn.Module):
    def __init__(self, variant: str, frames: int):
        super().__init__()
        from pytorchvideo.models.hub import x3d_m, x3d_s, x3d_xs

        models = {"x3d_xs": (x3d_xs, 4), "x3d_s": (x3d_s, 13), "x3d_m": (x3d_m, 16)}
        builder, expected_frames = models[variant]
        if frames != expected_frames:
            raise ValueError(f"{variant} requires {expected_frames} frames per clip")
        self.backbone = builder(pretrained=True)
        head = self.backbone.blocks[-1]
        self.feature_dim = head.proj.in_features
        head.proj = nn.Identity()
        head.activation = None
        head.dropout = None

    def forward(self, clips):
        # Input is N,T,H,W,C uint8 RGB; PyTorchVideo expects N,C,T,H,W.
        x = ((clips.float() / 255.0 - 0.45) / 0.225).permute(0, 4, 1, 2, 3).contiguous()
        return self.backbone(x)


def freeze_batch_norm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm3d):
            module.eval()
