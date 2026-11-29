"""Frozen adapters for the released SurgMotion and SurgRec-JEPA checkpoints."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
import hashlib
from pathlib import Path
import subprocess
import sys

from huggingface_hub import hf_hub_download
import numpy as np
import torch

from lasana_skill.config import Teacher


RELEASES = {
    "surgmotion": (
        "https://github.com/CAIR-HKISI/SurgMotion.git",
        "CAIR-HKISI/SurgMotion-vitl", "SurgMotion-vitl.pt",
    ),
    "surgrec_jepa": (
        "https://github.com/Siiichenggg/SurgRec.git",
        "SichengLu/SurgRec", "surgrec_jepa.pt",
    ),
}
SURGREC_SHA256 = "84040aa2e2fc015d03165903e6eec06282507f1d275e76efa97292457cd1bd3e"


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass
class FrozenEncoder:
    build_model: Callable[[], torch.nn.Module]
    name: str
    device: torch.device
    provenance: dict

    @cached_property
    def model(self) -> torch.nn.Module:
        return self.build_model()

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        model = self.model
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            tensor = torch.from_numpy(clip).to(self.device, dtype=torch.float32)
            mean = tensor.new_tensor((0.485, 0.456, 0.406))
            std = tensor.new_tensor((0.229, 0.224, 0.225))
            x = ((tensor / 255.0 - mean) / std).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            if self.name == "surgmotion":
                output = model([[x]], clip_indices=None)[0].mean(dim=1)
            else:
                output = model.forward_features(x)
        vector = output.squeeze(0).float().cpu().numpy()
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding from {self.name}: {vector.shape}")
        return vector


def _surgmotion(checkpoint: Path, frames: int, resolution: int):
    from evals.foundation_phase_probing.modelcustom import vit_encoder_multiclip

    return vit_encoder_multiclip.init_module(
        resolution=resolution,
        frames_per_clip=frames,
        checkpoint=str(checkpoint),
        model_kwargs={"encoder": {
            "checkpoint_key": "encoder", "img_temporal_dim_size": None,
            "model_name": "vit_large", "patch_size": 16, "tubelet_size": 2,
            "uniform_power": True, "use_rope": True,
        }},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False},
    )


def _surgrec(checkpoint: Path, frames: int, resolution: int):
    from surgrec_video.models.modeling_finetune_videomaev2 import VisionTransformer

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["encoder"]
    state = {key.removeprefix("module.backbone."): value for key, value in saved.items()}
    for key, bias in list(state.items()):
        if key.endswith(".attn.qkv.bias"):
            query, _, value = bias.chunk(3)
            state.setdefault(key.removesuffix("qkv.bias") + "q_bias", query)
            state.setdefault(key.removesuffix("qkv.bias") + "v_bias", value)
    has_bias = any(key.endswith(".attn.q_bias") for key in state)
    # The upstream ViT-L factory fixes qkv_bias. Use its architecture with the
    # bias configuration read from this checkpoint.
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), init_values=0.0,
        img_size=resolution, all_frames=frames, tubelet_size=2,
        num_classes=0, use_mean_pooling=True, qkv_bias=has_bias, use_checkpoint=False,
    )
    expected = model.state_dict()
    compatible = {key: value for key, value in state.items() if key in expected}
    # The released downstream builder generates a fixed position table and
    # initializes its pooling norm. The patch embedding and blocks come from the encoder.
    optional = {"pos_embed_buffer", "fc_norm.weight", "fc_norm.bias"}
    missing = expected.keys() - compatible.keys() - optional
    if missing:
        raise ValueError(f"SurgRec checkpoint is missing backbone tensors: {sorted(missing)[:8]}")
    model.load_state_dict(compatible, strict=False)
    return model


def load_teacher(spec: Teacher, upstream: Path, device: str | None = None) -> FrozenEncoder:
    source, hub, filename = RELEASES[spec.model]
    checkout = (spec.checkout or upstream / spec.model).resolve()
    if spec.checkout is None and not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", source, str(checkout)], check=True)
    if not checkout.is_dir():
        raise FileNotFoundError(checkout)
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    token = False if spec.model == "surgrec_jepa" else None
    checkpoint = spec.checkpoint or Path(hf_hub_download(hub, filename, token=token))
    digest = sha256(checkpoint)
    if spec.model == "surgrec_jepa" and digest != SURGREC_SHA256:
        raise ValueError("Expected the released surgrec_jepa.pt checkpoint")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    def build_model():
        build = _surgmotion if spec.model == "surgmotion" else _surgrec
        sys.path.insert(0, str(checkout))
        try:
            model = build(checkpoint, spec.sampling.frames, spec.sampling.crop_size)
        finally:
            sys.path.remove(str(checkout))
        return model.requires_grad_(False).eval().to(device)

    return FrozenEncoder(build_model, spec.model, device, {
        "model": spec.model, "checkpoint_sha256": digest, "upstream_revision": revision,
        "transform": "short-side-center-crop-imagenet-v1",
        "precision": "cuda-autocast-fp16" if device.type == "cuda" else "fp32",
    })
