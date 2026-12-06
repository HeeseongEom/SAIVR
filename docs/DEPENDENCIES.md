# Upstream work and separate assets

We thank the developers and contributors of Reg2RG, RadFM, BiomedCLIP,
PyTorch, Hugging Face Transformers/PEFT, OpenCLIP, timm, and the curators of
CT-RATE, RadGenome-ChestCT, RAD-ChestCT and AMOS-MM. We thank the CT-FineBench
authors for the evaluation framework used by the downstream error analysis.

- [Reg2RG](https://github.com/zhi-xuan-chen/Reg2RG): Apache-2.0; inherited license
  retained. SAIVR-specific files carry a modification notice.
- [RadFM](https://github.com/chaoyi-wu/RadFM): intellectual/experimental foundation;
  its competing model implementation is not included in this public package.
- [BiomedCLIP model card](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224):
  MIT-tagged external model. Download using OpenCLIP; no weights redistributed here.
- [Llama 3.1 model card and license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct):
  obtain the base weights under Meta's terms and any access requirements.
  Built with Llama. Source code's Apache license does not relicense Llama weights.
- [CT-FineBench paper](https://aclanthology.org/2026.acl-long.2038/) and
  [official QA release](https://huggingface.co/datasets/csyrf/CT-FineBench):
  Yuan et al., ACL 2026. The QA release is marked Apache-2.0. SAIVR's
  finding-error rules use saved extracted answers and candidate report text;
  the benchmark QA files and original CT/report datasets are not bundled.
- [RadGenome-ChestCT](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT),
  [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE),
  [RAD-ChestCT](https://zenodo.org/records/6406114),
  [AMOS-MM](https://era-ai-biomed.github.io/amos/dataset.html): users obtain data separately
  and follow each release's access and use conditions.

Checkpoint release bundles are planned but not included in this preparation.
Before distributing trained weights, include the base-model license/attribution
and the actual training-data/model release conditions in the checkpoint card.
Checkpoint hosting URLs, author affiliations, and publication metadata will be
added when their release details are finalized.
