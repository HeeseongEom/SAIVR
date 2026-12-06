# SPDX-License-Identifier: Apache-2.0
# Modified for the SAIVR modular release, December 2026; see NOTICE.
"""Fine-grained CT memory and shared Perceiver used in SAIVR."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .perceiver import Perceiver

class Contextualizer(nn.Module):
    def __init__(self, layers, grad_checkpoint=True):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x):
        for layer in self.layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

class AxialConvBlock(nn.Module):
    def __init__(self, dim, dilation, kernel_size=9):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        padding = dilation * (kernel_size - 1) // 2
        self.temporal = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=padding,
            dilation=dilation, groups=dim)
        self.out_proj = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x):
        # x: (patch positions, S, C)
        residual = x
        x = self.norm(x).transpose(1, 2)
        value, gate = self.in_proj(x).chunk(2, dim=1)
        x = self.temporal(value)
        x = F.silu(x) * torch.sigmoid(gate)
        return residual + self.out_proj(x).transpose(1, 2)

class BiomedCLIPPatchEncoder(nn.Module):
    """Frozen ViT-B/16 patch features; accepts an already constructed trunk."""
    def __init__(self, trunk, chunk_size=64):
        super().__init__()
        self.trunk = trunk.requires_grad_(False).eval()
        self.chunk_size = chunk_size

    @torch.no_grad()
    def forward(self, slices):
        param = next(self.trunk.parameters())
        slices = slices.to(device=param.device, dtype=param.dtype)
        return torch.cat([self.trunk.forward_features(x)[:, 1:, :]
                          for x in slices.split(self.chunk_size)], dim=0)

class CTMemory(nn.Module):
    def __init__(self, patch_encoder, dim=768, depth=4, readout_depth=4,
                 num_heads=8, kernel_size=9, freeze_contextualizer=True):
        super().__init__()
        self.dim = dim
        self.patch_encoder = patch_encoder.requires_grad_(False).eval()
        self.contextualizer = Contextualizer([
            AxialConvBlock(dim, 2 ** i, kernel_size) for i in range(depth)])
        self.perceiver = Perceiver(dim, readout_depth, num_heads)
        self.freeze_contextualizer = freeze_contextualizer
        self.contextualizer.requires_grad_(not freeze_contextualizer)

    def train(self, mode=True):
        super().train(mode)
        self.patch_encoder.eval()
        if self.freeze_contextualizer:
            self.contextualizer.eval()
        return self

    def encode(self, slices):
        # (S,196,D) -> (196,S,D): every patch position is contextualized along z.
        x = self.patch_encoder(slices).to(next(self.perceiver.parameters()).dtype)
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError('Patch encoder must return (slices, patches, dim)')
        x = self.contextualizer(x.permute(1, 0, 2))
        return x.permute(1, 0, 2).reshape(-1, self.dim)

    def region_tokens(self, queries, memory):
        return self.perceiver(queries, memory.unsqueeze(0).expand(queries.shape[0], -1, -1))
