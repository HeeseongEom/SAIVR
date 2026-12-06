"""Explicit, opt-in compact export; never run automatically during packaging."""
import argparse, json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from saivr.checkpoints import map_legacy_key, is_release_weight, resolve_weights

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--copy-weights',action='store_true',help='Explicitly authorize writing compact learned weights')
    a=p.parse_args();src=resolve_weights(a.source);out=Path(a.output)
    if not a.copy_weights:p.error('Use --copy-weights only after deciding to copy/export the checkpoint')
    if out.exists():p.error('Output exists; refusing to overwrite')
    if src.suffix=='.safetensors':
        with safe_open(src,framework='pt') as f:state={map_legacy_key(k):f.get_tensor(k).clone() for k in f.keys() if is_release_weight(map_legacy_key(k))}
    else:
        sd=torch.load(src,map_location='cpu',mmap=True,weights_only=True)
        state={map_legacy_key(k):v.clone() for k,v in sd.items() if is_release_weight(map_legacy_key(k))}
    if not any(k.startswith('memory.contextualizer.') for k in state):
        raise ValueError('The trained contextualizer is missing; cannot release a complete bundle')
    out.mkdir(parents=True)
    save_file(state,str(out/'saivr.safetensors'))
    config=json.loads(Path(a.config).read_text());(out/'config.json').write_text(json.dumps(config,indent=2))
    print(out)
if __name__=='__main__':main()
