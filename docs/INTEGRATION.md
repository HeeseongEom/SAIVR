# Model integration contract

The SAIVRModel constructor takes an initialized Hugging Face causal decoder,
tokenizer, and CTMemory instance. It does not create an optimizer or read data.
Module trainability is configurable. Default CTMemory freezes the image encoder
and z-contextualizer, as in Stage 2. The contextualizer is pretrained with a
full-report generation objective before Stage 2. Stage 1 uses
`CTMemory(..., freeze_contextualizer=False)` with a global visual readout and
decoder loss. Stage-1 readout weights are not transferred to Stage 2.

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
- `slices`: list of B tensors (S,3,224,224), with the specified preprocessing.
- `anatomy_ids`: list of B lists, one ID for each inserted anatomy block.
- `tag_starts`: list of B lists of the first token positions of reference tags
  in the interleaved sequence. Required when PAVR is enabled.

Training uses reference text (teacher forcing); no predicted-tag parsing is
used to select training query banks. Inference uses only the generated report.
The chest release parser matches token suffixes for `anatomy: `; the space is
part of the historic Llama checkpoint contract. The optional `text_colon` parser
is for independently trained/tokenized models, not a default change to the paper
checkpoints. Each anatomy block is inserted once; repeated mentions do not reinsert.

### Tag insertion and PAVR boundaries

Visual-token insertion and removal of the preceding visual block are separate
events. The paper specifies the following boundaries, which the implementation
preserves:

| Event | Teacher-forced training | Cached inference |
| :--- | :--- | :--- |
| Select the anatomy | Reference anatomy tag | Completed tag in generated text |
| Insert the selected anatomy tokens | After the complete reference tag, before its findings | After recognizing the complete generated tag, before its findings |
| Restrict the preceding anatomy tokens | From the first token of the next reference tag | After recognizing the complete next generated tag |

The different restriction boundaries are stated explicitly in the paper's
Previous-anatomy visual restriction subsection and its attention-mask equation.
In `SAIVRModel.forward`, the next `tag_starts` entry becomes the preceding
block's `retire_at`. In `generate_report`, matching the generated tag suffix
triggers eviction before insertion of the current block. Thus, the preceding
visual block remains directly accessible while the next tag is processed at
inference, but is masked at those positions during training. It is unavailable
for direct attention during the subsequent findings in both settings.

Earlier visual information can survive indirectly in retained text states.
The global prefix always stays accessible. Moving the training boundary to the
end of the tag would change the published training procedure.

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
