# Model integration contract

The SAIVRModel constructor takes an initialized Hugging Face causal decoder,
tokenizer, and CTMemory instance. It does not create an optimizer or read data.
The caller controls which modules are trainable. Default CTMemory freezes the
image encoder and z-contextualizer, as in Stage 2. Before Stage 2, pretrain the
contextualizer with your full-report generation objective; initializing a frozen
random contextualizer is not a replacement for that pretraining. For Stage 1,
construct CTMemory with freeze_contextualizer=False and attach your own global
readout/decoder loss. Stage-1 readout weights are not transferred to Stage 2.

The shared readout is `saivr.perceiver.Perceiver`, also available as
`from saivr import Perceiver`. `CTMemory.perceiver` uses query self-attention,
cross-attention to CT memory, and feed-forward blocks. The checkpoint loader
maps earlier `bridge.compressor.*` and `memory.compressor.*` weights to
`memory.perceiver.*`; this changes names only, not the computation.

For forward(), provide:

- `input_ids`: (B,T), with Kg reserved image-pad slots in the prompt and Ka
  contiguous slots immediately after each reference anatomy tag.
- `attention_mask`: (B,T), one for nonpadding positions, zero for padding.
- `labels`: (B,T), next-token LM labels; the decoder shifts them internally.
  Set prompt, padding and inserted visual slots to -100.
- `slices`: list of B tensors (S,3,224,224), normalized by your preprocessing.
- `anatomy_ids`: list of B lists, one ID for each inserted anatomy block.
- `tag_starts`: list of B lists of the first token positions of reference tags
  in the interleaved sequence. Required when PAVR is enabled.

Training uses reference text (teacher forcing); no predicted-tag parsing is
used to select training query banks. Inference uses only the generated report.
The chest release parser matches token suffixes for `anatomy: `; the space is
part of the historic Llama checkpoint contract. The optional `text_colon` parser
is for independently trained/tokenized models, not a default change to the paper
checkpoints. Each anatomy block is inserted once; repeated mentions do not reinsert.

PAVR training mask begins at the first token of the next anatomy tag, whereas
cached inference evicts after complete tag recognition. This boundary difference
is intentional and matches the paper. Earlier visual information can survive
indirectly in retained text states. The global prefix always stays accessible.

```python
mask = PAVR.attention_mask(padding_mask,
    [[VisualBlock(start=20, length=4, retire_at=80)]], dtype=torch.float32)
past = PAVR.evict(past, start=20, length=4)
```

Only local visual blocks enter the block list. After KV eviction, continue the
original monotonically increasing position IDs: do not recompute RoPE positions
from the shortened cache length. Use a decoder backend accepting custom additive
4D masks (tested eager/SDPA, not FlashAttention2). Legacy K/V tuples are returned;
for a decoder requiring DynamicCache, adapt with from_legacy_cache.
