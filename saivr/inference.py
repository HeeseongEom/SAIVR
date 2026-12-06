# SPDX-License-Identifier: Apache-2.0
# SAIVR release refactoring, December 2026; see NOTICE.
"""Checkpoint inference only. No training dataset or training loop is shipped."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

CLIP_MEAN = (.48145466, .4578275, .40821073)
CLIP_STD = (.26862954, .26130258, .27577711)

def load_volume(path, dataset, max_slices=256):
    if dataset == 'radchest':
        with np.load(path, allow_pickle=False) as z:
            ct = z['ct']
        if ct.ndim != 3: raise ValueError('RAD-ChestCT ct array must have shape (S,H,W)')
    else:
        import nibabel as nib
        nii = nib.load(str(path), mmap=True)
        if dataset == 'amos': nii = nib.as_closest_canonical(nii)
        ct = np.asarray(nii.dataobj).astype(np.float32).transpose(2, 0, 1)
    if ct.ndim != 3 or ct.shape[0] < 1: raise ValueError('Expected a nonempty 3D volume')
    count = ct.shape[0]
    idx = torch.arange(count) if count <= max_slices else torch.linspace(0, count-1, max_slices).round().long().unique()
    x = torch.from_numpy(np.ascontiguousarray(ct[idx.numpy()], dtype=np.float32))
    if not torch.isfinite(x).all(): raise ValueError('Non-finite image intensity')
    x = (x.clamp(-1000, 200) + 1000) / 1200
    x = F.interpolate(x[:, None], size=(224,224), mode='bilinear', align_corners=False).repeat(1,3,1,1)
    return (x - x.new_tensor(CLIP_MEAN)[None,:,None,None]) / x.new_tensor(CLIP_STD)[None,:,None,None]

def discover(root, dataset, manifest=None):
    root = Path(root)
    if manifest:
        p = Path(manifest)
        if p.suffix == '.csv':
            with p.open() as f: rows = list(csv.DictReader(f))
        elif p.suffix == '.jsonl':
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        else: raise ValueError('Manifest must be CSV/JSONL with id,path fields')
        result = [(str(r['id']), root/r['path']) for r in rows]
    else:
        ext = '*.npz' if dataset == 'radchest' else '*.nii.gz'
        result = [(p.name, p) for p in sorted(root.rglob(ext))]
    if len({i for i,p in result}) != len(result): raise ValueError('Duplicate case IDs; supply an explicit manifest')
    if not result: raise ValueError('No input volumes found')
    missing = [str(p) for i,p in result if not p.is_file()]
    if missing: raise FileNotFoundError(f'Missing input volumes: {missing[:5]}')
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--config')
    p.add_argument('--dataset', choices=['radgenome','radchest','amos'], required=True)
    p.add_argument('--data-root', required=True); p.add_argument('--manifest')
    p.add_argument('--output', required=True); p.add_argument('--llm'); p.add_argument('--biomedclip-cache')
    p.add_argument('--device', default='cuda'); p.add_argument('--max-new-tokens', type=int)
    p.add_argument('--shard-id', type=int, default=0); p.add_argument('--num-shards', type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.shard_id < a.num_shards: p.error('Invalid shard selection')
    from .checkpoints import from_checkpoint
    model = from_checkpoint(a.checkpoint, a.config, llm=a.llm, biomedclip_cache=a.biomedclip_cache, device=a.device)
    cfg = model.release_config
    if (a.dataset == 'amos') != (cfg['cohort'] == 'amos'):
        p.error('Use the AMOS checkpoint for AMOS; chest checkpoint for RadGenome/RAD-ChestCT')
    torch.manual_seed(42); np.random.seed(42)
    rows = discover(a.data_root, a.dataset, a.manifest)[a.shard_id::a.num_shards]
    output = Path(a.output); output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): p.error('Output exists; choose a new output (avoids mixing checkpoint predictions)')
    limit = a.max_new_tokens or cfg['max_new_tokens']
    with output.open('x') as f:
        for i, (case_id, path) in enumerate(rows):
            slices = load_volume(path, a.dataset, cfg['max_slices']).to(a.device)
            # AMOS used bf16 autocast throughout; chest used fp32 visual / fp16 LLM.
            use_amp = cfg['precision'] == 'bfloat16' and a.device.startswith('cuda')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                text = model.generate_report(slices, max_new_tokens=limit)
            f.write(json.dumps(dict(id=case_id, prediction=text, **model.last_generation))+'\n'); f.flush()
            print(f'{i+1}/{len(rows)} {case_id}', flush=True)

if __name__ == '__main__': main()
