# SPDX-License-Identifier: Apache-2.0
# Modified for the SAIVR modular release, December 2026; see NOTICE.
"""Shared Perceiver for extracting global and anatomy tokens from CT memory."""
from torch import nn

class PerceiverLayer(nn.Module):
    def __init__(self, dim=768, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ca = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                nn.Linear(int(dim * mlp_ratio), dim))
        # interpretability capture (default OFF -> production path is byte-identical)
        self.capture_attn = False
        self.attn_ca = None
        self.attn_sa = None

    def forward(self, q, mem):
        h = self.norm_sa(q)
        if self.capture_attn:
            sa_out, self.attn_sa = self.self_attn(h, h, h, need_weights=True,
                                                  average_attn_weights=False)
            q = q + sa_out
        else:
            q = q + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.norm_ca(q)
        if self.capture_attn:
            ca_out, self.attn_ca = self.cross_attn(h, mem, mem, need_weights=True,
                                                   average_attn_weights=False)
            q = q + ca_out                                 # (R,heads,T,L) stashed in self.attn_ca
        else:
            q = q + self.cross_attn(h, mem, mem, need_weights=False)[0]
        q = q + self.ff(self.norm_ff(q))
        return q

class Perceiver(nn.Module):
    """Shared Perceiver: (queries (R,T,dim), memory (R,L,dim)) -> (R,T,dim)."""

    def __init__(self, dim=768, depth=4, num_heads=8):
        super().__init__()
        self.layers = nn.ModuleList([PerceiverLayer(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, queries, memory):
        q = queries
        for layer in self.layers:
            q = layer(q, memory)
        return self.norm(q)

    def set_capture(self, on=True):
        for l in self.layers:
            l.capture_attn = on
            if not on:
                l.attn_ca = l.attn_sa = None

    def collect_attn(self):
        """-> (cross list, self list), each entry per layer: (R,heads,T,L)/(R,heads,T,T)."""
        return [l.attn_ca for l in self.layers], [l.attn_sa for l in self.layers]
