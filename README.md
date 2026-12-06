# SAIVR

**Structured Anatomy-Interleaved Visual Referring for 3D CT Report Generation**

**Keywords:** Radiology Report Generation · CT · 3D Vision Language Model · Interleaved Generation

Reusable SAIVR model code and **Previous-Anatomy Visual Restriction (PAVR)**.
The package supplies CT memory, global/anatomy query readout, teacher-forced
model forward, online tag routing and PAVR mask/cache utilities. You supply
your own training data preparation, loader, optimizer and training loop.
The only dataset-facing application included is inference from released weights.

## Install

```bash
conda env create -f environment.yml
conda activate saivr
```

Or install the CUDA-compatible PyTorch wheels for your hardware, then
`pip install -r requirements.txt && pip install -e .`.
The paper implementation was checked with Transformers 4.45.2 and PEFT 0.13.2;
cache APIs in newer Transformers releases may differ. No FlashAttention or
DeepSpeed installation is needed for checkpoint inference.

## Integrate the modules

```python
from saivr import SAIVRModel, CTMemory, BiomedCLIPPatchEncoder, PAVR, VisualBlock

# Construct your own tokenizer, decoder (optionally LoRA-adapted) and ViT trunk.
memory = CTMemory(BiomedCLIPPatchEncoder(biomedclip_trunk))
model = SAIVRModel(decoder, tokenizer, memory, pavr=True)
# batch is your own interleaved tensor batch, not a shipped dataset/loader.
output = model(**batch)
output.loss.backward()
```

See [the integration contract](docs/INTEGRATION.md) for GT-tag insertion, labels,
query indexing, PAVR training boundaries and inference position handling.
`PAVR.attention_mask(...)` and `PAVR.evict(...)` are usable independently.

## Checkpoint inference

Two chest checkpoints (SAIVR and SAIVR+PAVR) and two AMOS checkpoints are supported.
Weights will be distributed separately; this source release contains no weights.
Each bundle has `config.json` and `saivr.safetensors`; download the Llama base
model separately. The same chest bundle supports RadGenome and RAD-ChestCT.

```bash
saivr-infer --checkpoint checkpoints/chest_saivr_pavr \
  --dataset radgenome --data-root /data/radgenome/valid_preprocessed \
  --output results/radgenome.jsonl
saivr-infer --checkpoint checkpoints/chest_saivr_pavr \
  --dataset radchest --data-root /data/radchest \
  --output results/radchest.jsonl
saivr-infer --checkpoint checkpoints/amos_saivr_pavr \
  --dataset amos --data-root /data/amos/images \
  --manifest /data/amos/test_manifest.jsonl --output results/amos.jsonl
```

The optional manifest contains `{"id":"example", "path":"volume.nii.gz"}`
per line, or CSV `id,path`. Use it to select the official evaluation partition.
Without it, all volumes beneath `--data-root` are processed, not an implied test
split. No GT reports or organ masks are required. RAD-ChestCT uses `.npz` with
`ct` in `(S,H,W)` HU; RadGenome uses its released preprocessed NIfTI volumes.
AMOS NIfTI is reoriented to canonical RAS. All use full-volume uniform sampling
(up to 256 slices), HU [-1000,200], bilinear 224x224 and CLIP normalization.

Use `--llm /path/to/base_llm` and `--biomedclip-cache /path/to/hf/cache` for local
assets. `--num-shards N --shard-id i` enables independent GPU processes with
**different output files**. Inference errors fail explicitly; no case is silently
substituted by a neighboring scan.

## Finding recovery, omission and false negation

Given existing CT-FineBench extraction results, the code reproduces the paper's
chest rules without further LLM calls. This release provides executable rules
from Supplementary Section S3.1, rather than a table of preassigned case labels.
The same finding-specific rules are applied to each eligible question:

```bash
saivr-omission --input ctfb_with_reports.jsonl --output results/finding_errors
```

See [input format and definitions](docs/FINDING_ERRORS.md). Report text must be
exactly the candidate text supplied to CT-FineBench. Patient IDs are explicit so
repeated examinations are bootstrapped together. These are automated text-level
rules, not image-grounded adjudication. AMOS does not use the chest lexicon.
The command writes per-question decisions and aggregate rates with confidence
intervals. This is SAIVR's additional error analysis using CT-FineBench answers;
it does not replace the official CT-FineBench score or redistribute its QA bank.

## Reproducibility and scope

The implementation preserves query-bank order and generation/parser behavior
of the paper checkpoints. Anatomy IDs use checkpoint order, not display order.
`trachea and bronchie` is a historical checkpoint tag and is intentionally
retained for compatibility. The shared query readout is a four-layer transformer
with query self-attention, memory cross-attention and feed-forward blocks
(the research configuration called it `qformer`). No competing-model code,
training scripts, dataset training loaders or private experiment results ship here.

See [release validation](docs/VALIDATION.md) for the tested contracts and limits.

## Acknowledgements and license

Our implementation builds on [Reg2RG](https://github.com/zhi-xuan-chen/Reg2RG).
We thank its authors for releasing their code, and the teams behind
[BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
and [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
for the pretrained models used by SAIVR.

We also thank the authors of [RadFM](https://github.com/chaoyi-wu/RadFM),
the curators of [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE),
[RadGenome-ChestCT](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT),
[RAD-ChestCT](https://zenodo.org/records/6406114), and
[AMOS-MM](https://era-ai-biomed.github.io/amos/dataset.html), and the developers
of the open-source libraries that support this work. Our supplementary
finding-error analysis uses extracted answers from
[CT-FineBench](https://aclanthology.org/2026.acl-long.2038/), whose
[QA benchmark](https://huggingface.co/datasets/csyrf/CT-FineBench) is distributed
by its authors.

See [NOTICE](NOTICE), [LICENSE](LICENSE), and [upstream asset details](docs/DEPENDENCIES.md).
The source code is Apache-2.0. Datasets and pretrained/checkpoint weights have
separate conditions; no rights to them are granted by the source-code license.
This is research software, not a clinically validated diagnostic product.

Publication metadata and checkpoint download links will be added at release.
