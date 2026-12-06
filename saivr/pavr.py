# SPDX-License-Identifier: Apache-2.0
# Modified for the SAIVR modular release, December 2026; see NOTICE.
"""PAVR for caller-owned training and cached decoding loops.

Training retires previous anatomy blocks at the FIRST token of the next tag.
Inference evicts after the COMPLETE next tag is recognized. Global and text
states survive. Absolute position IDs must continue increasing after eviction.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class VisualBlock:
    start: int
    length: int
    retire_at: int

class PAVR:
    @staticmethod
    def attention_mask(attention_mask, blocks, dtype):
        """Return additive (B,1,T,T) causal mask. blocks is a list per batch.

        Global visual tokens are deliberately not included in blocks.
        Each VisualBlock.retire_at is the next tag's first token, or T for last.
        Use eager/SDPA attention supporting 4D additive masks, not FlashAttention2.
        """
        if not dtype.is_floating_point:
            raise TypeError('Attention mask dtype must be floating point')
        b, t = attention_mask.shape
        if len(blocks) != b:
            raise ValueError('One block list is required per batch item')
        floor = torch.finfo(dtype).min
        mask = torch.zeros((b, 1, t, t), device=attention_mask.device, dtype=dtype)
        future = torch.ones(t, t, device=mask.device, dtype=torch.bool).triu(1)
        mask.masked_fill_(future, floor)
        mask.masked_fill_(attention_mask[:, None, None, :].eq(0), floor)
        for bi, row in enumerate(blocks):
            for block in row:
                if not 0 <= block.start < block.start + block.length <= block.retire_at <= t:
                    raise ValueError(f'Invalid visual block: {block}')
                mask[bi, :, block.retire_at:, block.start:block.start + block.length] = floor
        return mask

    @staticmethod
    def to_legacy(cache):
        if cache is None or isinstance(cache, tuple):
            return cache
        if hasattr(cache, 'to_legacy_cache'):
            return cache.to_legacy_cache()
        raise TypeError('Unsupported cache; use tuple cache or DynamicCache')

    @staticmethod
    def cache_length(cache):
        cache = PAVR.to_legacy(cache)
        return 0 if cache is None else cache[0][0].shape[-2]

    @staticmethod
    def evict(cache, start, length):
        """Return legacy K/V tuples with only the selected visual block removed.

        Convert back with DynamicCache.from_legacy_cache when a decoder needs it.
        Cache indices and monotonically increasing position_ids are distinct.
        """
        cache = PAVR.to_legacy(cache)
        size = PAVR.cache_length(cache)
        if length < 0 or start < 0 or start + length > size:
            raise ValueError('Eviction interval outside cache')
        if length == 0:
            return cache
        return tuple((torch.cat((k[..., :start, :], k[..., start+length:, :]), -2),
                      torch.cat((v[..., :start, :], v[..., start+length:, :]), -2))
                     for k, v in cache)
