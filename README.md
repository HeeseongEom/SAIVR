# SAIVR

**Structured Anatomy-Interleaved Visual Referring for 3D CT Report Generation**

SAIVR supplies anatomy-specific visual evidence as each anatomical finding is
generated. **Previous-Anatomy Visual Restriction (PAVR)** focuses direct visual
access on the current anatomy while retaining global context and report history.

[Demo](#demo) · [Abstract](#abstract) · [Method](#method) · [Main results](#main-results) ·
[Install](#install) · [Checkpoint inference](#checkpoint-inference)

- **Internal chest CT:** CA-F1 **0.3913**, a **52.0% relative improvement** over Reg2RG (0.2574).
- **External chest CT:** CA-F1 **0.2928**, a **42.4% relative improvement** over CT-GRAPH (0.2056).
- **Abdominal CT:** GREEN **0.3730** and RaTE **0.6546** on AMOS-MM, the highest scores in the reported comparison.

These results are from the final submitted manuscript. The chest comparisons
above use the strongest prior method by CA-F1 on each dataset.

## Demo

![Colored vertical anatomy queries, persistent global context, and report generation with synchronized axial and sagittal CT views.](assets/demo/saivr_report_generation.gif)

A 13-second playback with the original saved report text and anatomy order.
Following Figure 2, the schematic uses striped learnable queries and solid
visual tokens, with a persistent global connection. Each anatomical segment shows an illustrative
superior-to-inferior CT sweep; the narrow sagittal view marks the current slice.
Query flow and playback timing are schematic. Anatomical masks are display
guides, not model inputs or predicted localizations.

## Abstract

> Automated radiology report generation has emerged as a promising approach to reducing radiologists' workload. However, 3D computed tomography (CT) reporting remains challenging, as clinically relevant evidence spans hundreds of slices and anatomical regions and must be translated into accurate findings.
>
> We propose **Structured Anatomy-Interleaved Visual Referring (SAIVR)**, a framework that introduces an architectural inductive bias toward evidence–finding correspondence by interleaving anatomy-specific visual tokens with corresponding findings. SAIVR first pretrains fine-grained visual semantics in a CT memory space, and then interleaves explicitly referable visual evidence by extracting and inserting the corresponding anatomy tokens from this memory before generating each anatomical finding.
>
> To strengthen current-region visual referring, we further introduce **Previous-Anatomy Visual Restriction (PAVR)**, which masks attention to earlier anatomy tokens during training and evicts their key–value cache entries during inference, preserving global visual context and report history.
>
> We evaluate SAIVR and PAVR on RadGenome-ChestCT, external RAD-ChestCT, and abdomen-focused AMOS-MM. On RadGenome-ChestCT, SAIVR and SAIVR with PAVR improve clinical accuracy F1 (CA-F1) from 0.2574 for the strongest prior method to 0.3417 (+32.8%) and 0.3913 (+52.0%), respectively, with higher CRG and CT-FineBench scores. On external RAD-ChestCT, SAIVR with PAVR improves CA-F1 from 0.2056 for the strongest prior method to 0.2928 (+42.4%), supporting generalizability, while abdominal evaluation supports applicability beyond chest CT. Further analyses show that PAVR reduces finding omissions and false negations while enhancing mean anatomical selectivity, suggesting that stronger visual referring contributes to improved clinical performance.

## Method

**SAIVR** first pretrains a fine-grained CT memory with a full-report generation
objective. Stage 2 freezes the memory and learns global and anatomy queries,
a shared **Perceiver**, the visual projector, and decoder adaptation. Global
visual tokens remain available throughout generation. A completed anatomy tag
selects the corresponding queries, whose visual tokens are inserted before
the associated findings. Training uses reference tags; inference parses the
generated tags online.

![Figure 2: Two-stage CT-memory pretraining and anatomy-interleaved report generation.](assets/figures/Figure_2.png)

*Figure 2. Two-stage learning and anatomy-interleaved visual referring, reproduced
from the final submitted manuscript.*

**PAVR** masks attention to previous anatomy-token blocks during training and
evicts their key–value cache entries during inference. The global visual prefix
and preceding report text remain accessible.

<details>
<summary><strong>Figure 3: PAVR training mask and inference-time KV-cache eviction</strong></summary>

![Figure 3: PAVR attention masking and cache eviction.](assets/figures/Figure_3.png)

Training-time masking starts at the first token of the next anatomy tag;
inference-time eviction occurs after the complete tag is recognized. Both
restrict direct access to previous anatomy tokens during subsequent findings.

</details>

## Main results

Clinical metrics from Tables 1–2 of the final submitted manuscript are shown
below. Higher is better; **bold** marks the best score in each column. Baseline
uses the same pretrained CT memory and query allocation but supplies all visual
tokens in the initial prefix. CA metrics use reference-positive-count weighting
across abnormality labels; CRG uses pooled label counts.

### RadGenome-ChestCT

| Method | CA-Precision | CA-Recall | CA-F1 | CRG | CT-FineBench |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MedBLIP | 0.3153 | 0.1401 | 0.1812 | 0.3518 | 0.2095 |
| M3D | 0.5139 | 0.1218 | 0.1850 | 0.3570 | 0.1532 |
| Med3DVLM | 0.4933 | 0.0759 | 0.1249 | 0.3468 | 0.1050 |
| RadFM | 0.4056 | 0.1202 | 0.1721 | 0.3537 | 0.1318 |
| CT-CHAT | 0.3909 | 0.0385 | 0.0660 | 0.3401 | 0.0750 |
| Reg2RG | 0.5257 | 0.1931 | 0.2574 | 0.3712 | 0.2241 |
| CT-GRAPH | 0.5232 | 0.1514 | 0.2228 | 0.3641 | 0.1720 |
| Baseline | 0.5711 | 0.2502 | 0.3269 | 0.3878 | 0.2756 |
| SAIVR | **0.5791** | 0.2593 | 0.3417 | 0.3906 | 0.2699 |
| **SAIVR + PAVR (ours)** | 0.4863 | **0.3435** | **0.3913** | **0.4021** | **0.3542** |

### RAD-ChestCT (external evaluation)

| Method | CA-Precision | CA-Recall | CA-F1 | CRG |
| :--- | ---: | ---: | ---: | ---: |
| MedBLIP | 0.4892 | 0.1112 | 0.1638 | 0.3480 |
| M3D | 0.5875 | 0.1590 | 0.2269 | 0.3633 |
| Med3DVLM | 0.6566 | 0.1412 | 0.1909 | 0.3606 |
| RadFM | 0.4814 | 0.1238 | 0.1821 | 0.3499 |
| CT-CHAT | 0.4713 | 0.0363 | 0.0646 | 0.3392 |
| Reg2RG | 0.5069 | 0.0872 | 0.1196 | 0.3438 |
| CT-GRAPH | 0.5469 | 0.1348 | 0.2056 | 0.3568 |
| Baseline | 0.6459 | 0.1979 | 0.2650 | 0.3674 |
| SAIVR | **0.6675** | 0.1852 | 0.2622 | 0.3677 |
| **SAIVR + PAVR (ours)** | 0.5916 | **0.2139** | **0.2928** | **0.3683** |

External evaluation uses the 16 matched abnormality labels. Reference reports
are unavailable, so CT-FineBench and text-overlap metrics are not reported.

### AMOS-MM

| Method | GREEN | RaTE |
| :--- | ---: | ---: |
| MedBLIP | 0.2950 | 0.5991 |
| M3D | 0.3168 | 0.6204 |
| Med3DVLM | 0.1753 | 0.5273 |
| RadFM | 0.3477 | 0.6378 |
| CT-CHAT | 0.3125 | 0.6194 |
| Baseline | 0.3675 | 0.6359 |
| SAIVR | 0.3580 | 0.6472 |
| **SAIVR + PAVR (ours)** | **0.3730** | **0.6546** |

AMOS-MM uses separate training and evaluation. GREEN and RaTE average the
chest, abdomen, and pelvis scores equally.

On chest CT, PAVR improves recall with lower precision than SAIVR alone.
Reg2RG and CT-CHAT retain higher text-overlap scores on RadGenome-ChestCT.

![Figure 4: Clinical performance across anatomical regions and abnormality labels.](assets/figures/Figure_4.png)

*Figure 4. Clinical performance by anatomical region (top) and abnormality label
(bottom). CT-FineBench\* groups full-report question scores according to positive
reference labels in each anatomical description; a question can contribute to
multiple regions. It is not an independently scored section-report metric.
Others combines breast, thyroid, bone, and trachea and bronchi; Device denotes
medical material.*

### Finding-level results

| Method | Finding recovery ↑ | Finding omission ↓ | False negation ↓ |
| :--- | ---: | ---: | ---: |
| Reg2RG | 19.2% | 55.2% | 25.6% |
| SAIVR | 27.5% | 48.6% | 23.9% |
| **SAIVR + PAVR (ours)** | **38.3%** | **42.3%** | **19.0%** |

These are automated text-level results for 5,358 reference-positive
finding-existence questions from 1,383 examinations. Unclear cases remain in
the denominator. See the [analysis code and input contract](docs/FINDING_ERRORS.md).

## Code

Reusable SAIVR model code and PAVR mask/cache utilities are provided as modules.
The package includes CT memory, the shared Perceiver, global/anatomy queries,
teacher-forced model forward, and online tag routing. Supply your own training
data preparation, loader, optimizer, and training loop. Dataset-facing inference
from the separately released checkpoints is supported below.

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

## Acknowledgements and license

This research was supported by the **Advanced GPU Utilization Support Program**
funded by the Government of the Republic of Korea (Ministry of Science and ICT),
as acknowledged in the manuscript. We thank the **National IT Industry Promotion
Agency (NIPA)** for its support through this program
([official program information](https://www.nipa.kr/home/bsnsAll/0/nttDetail?bbsNo=4&bsnsDtlsIemNo=849&nttNo=16976&tab=2)).

The manuscript also acknowledges the National Research Foundation of Korea
(NRF), funded by MSIT (RS-2026-25479661); the SNUH Research Fund
(04-2025-2060 and 03-2026-2070); and the Korea Health Technology R&D Project
through KHIDI, funded by the Ministry of Health & Welfare (RS-2024-00439549).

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

Publication metadata and checkpoint download links will be added when available.
