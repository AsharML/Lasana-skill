"""Compact shared-projection length-invariant Softmax-MIL head for Gate 0."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CompactSoftmaxMIL(nn.Module):
    """Shared bottleneck (d <= 64) + per-rubric Softmax-MIL linear head.

    At the default (in_dim=1024, proj_dim=24, num_rubrics=9), trainable
    parameters total 25,089 (strictly inside the ~10k-30k SPEC_01 budget).
    """

    def __init__(
        self,
        in_dim: int = 1024,
        proj_dim: int = 24,
        num_rubrics: int = 9,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if not (1 <= proj_dim <= 64):
            raise ValueError(f"proj_dim must satisfy 1 <= d <= 64, got {proj_dim}")
        if in_dim < 1 or num_rubrics < 1:
            raise ValueError("in_dim and num_rubrics must be positive integers")

        self.in_dim = in_dim
        self.proj_dim = proj_dim
        self.num_rubrics = num_rubrics

        self.proj = nn.Linear(in_dim, proj_dim)
        self.norm = nn.LayerNorm(proj_dim)
        self.drop = nn.Dropout(dropout)

        self.q = nn.Parameter(torch.empty(num_rubrics, proj_dim))
        self.v = nn.Parameter(torch.empty(num_rubrics, proj_dim))
        self.beta = nn.Parameter(torch.zeros(num_rubrics))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.proj_dim)
        nn.init.uniform_(self.q, -bound, bound)
        nn.init.uniform_(self.v, -bound, bound)
        nn.init.zeros_(self.beta)

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Compute rubric predictions and normalized window attention weights.

        Args:
            x: Window features of shape ``[B, T, in_dim]``.
            mask: Boolean validity mask of shape ``[B, T]`` (True = valid window).

        Returns:
            preds: Predicted scores ``[B, R]``.
            attn: Softmax-normalized attention weights ``[B, R, T]`` summing to 1.0
                across valid windows for every batch item and rubric.
        """
        if x.ndim != 3 or mask.ndim != 2:
            raise ValueError(f"Expected x [B, T, D] and mask [B, T], got {x.shape} and {mask.shape}")
        if x.shape[:2] != mask.shape:
            raise ValueError(f"Mismatched batch/time dims: x={x.shape}, mask={mask.shape}")
        mask_bool = mask.to(dtype=torch.bool, device=x.device)
        if not mask_bool.any(dim=-1).all():
            raise ValueError("Every bag must contain at least one valid window")

        h = self.drop(self.norm(self.proj(x)))  # [B, T, d]

        logits = torch.einsum("btd,rd->brt", h, self.q).float()  # [B, R, T]
        logits = logits.masked_fill(~mask_bool[:, None, :], float("-inf"))
        attn = F.softmax(logits, dim=-1)  # [B, R, T], fp32 exact sum == 1.0

        win_scores = torch.einsum("btd,rd->brt", h, self.v) + self.beta[None, :, None]
        preds = (attn.to(dtype=win_scores.dtype) * win_scores).sum(dim=-1)  # [B, R]
        return preds, attn


def attention_entropy(attn: Tensor, mask: Tensor, eps: float = 1e-12) -> Tensor:
    """Compute mean diagnostic attention entropy H(a_r) in nats per rubric [R].

    Diagnostic only — never added as a blind regularization penalty.
    """
    mask_bool = mask.to(dtype=torch.bool, device=attn.device)[:, None, :]
    probs = attn.float().clamp_min(0.0) * mask_bool.float()
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)  # [B, R]
    return entropy.mean(dim=0)  # [R]


def count_trainable_params(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
