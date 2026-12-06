# SPDX-License-Identifier: Apache-2.0
# SAIVR release refactoring, December 2026; see NOTICE.
"""Checkpoint-only construction, separate from the tensor-only model API."""
import json
from pathlib import Path
import torch
from .model import SAIVRModel
from .visual import CTMemory, BiomedCLIPPatchEncoder

BASE_PREFIXES = ('decoder.', 'memory.patch_encoder.')

def map_legacy_key(key):
    """Normalize research and earlier release names to the public Perceiver API."""
    if key == 'shared_query': return 'global_queries'
    if key == 'region_queries': return 'anatomy_queries'
    for old, new in [('lang_model.', 'decoder.'), ('bridge.', 'memory.')]:
        if key.startswith(old):
            key = new + key[len(old):]
            break
    if key.startswith('memory.compressor.'):
        key = 'memory.perceiver.' + key[len('memory.compressor.'):]
    return key

def is_release_weight(key):
    return '.lora_' in key or not key.startswith(BASE_PREFIXES)

def resolve_weights(path):
    p = Path(path)
    if p.is_file(): return p
    for name in ('saivr.safetensors', 'compact.safetensors', 'model.safetensors', 'pytorch_model.bin'):
        if (p/name).is_file(): return p/name
    raise FileNotFoundError(f'No explicit checkpoint in {p}; select a final/checkpoint-step directory')

def load_weights(model, path, *, memory_checkpoint=None):
    """Load weights without executing pickle objects or silently accepting gaps.

    Frozen pretrained LLM/ViT are reconstructed from their own releases. All
    learned weights including the frozen pretrained z-contextualizer are required.
    Original research state-dict names and clean release names are accepted.
    """
    target = model.state_dict()
    loaded, extra = set(), []
    def apply(key, tensor):
        key = map_legacy_key(key)
        if key not in target:
            extra.append(key); return
        if tensor.shape != target[key].shape:
            raise ValueError(f'Shape mismatch for {key}: {tensor.shape} != {target[key].shape}')
        target[key].copy_(tensor)
        loaded.add(key)
    with torch.no_grad():
        p = resolve_weights(path)
        if p.suffix == '.safetensors':
            from safetensors import safe_open
            with safe_open(p, framework='pt', device='cpu') as f:
                for key in f.keys(): apply(key, f.get_tensor(key))
        else:
            state = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
            if 'state_dict' in state: state = state['state_dict']
            for key, value in state.items(): apply(key, value)
        if memory_checkpoint is not None:
            from safetensors import safe_open
            with safe_open(memory_checkpoint, framework='pt', device='cpu') as f:
                for key in f.keys():
                    if map_legacy_key(key).startswith('memory.contextualizer.'):
                        apply(key, f.get_tensor(key))
    required = {k for k in target if is_release_weight(k)}
    missing = sorted(required - loaded)
    if missing or extra:
        raise RuntimeError(f'Checkpoint incomplete/incompatible: missing={missing[:10]}, extra={extra[:10]}')
    return dict(loaded_tensors=len(loaded), learned_tensors=len(required), weights=str(p))

def from_checkpoint(checkpoint, config=None, *, llm=None, biomedclip_cache=None, device='cuda'):
    """Load a released bundle or an explicitly selected original checkpoint."""
    from transformers import AutoTokenizer, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model
    import open_clip
    cp = Path(checkpoint)
    cfg = json.loads(Path(config or cp/'config.json').read_text())
    if cfg.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint config version')
    name = llm or cfg['base_llm']
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.pad_token = tokenizer.eos_token
    decoder = LlamaForCausalLM.from_pretrained(name, torch_dtype=torch.float16, attn_implementation='sdpa')
    decoder = get_peft_model(decoder, LoraConfig(task_type='CAUSAL_LM', inference_mode=False,
        r=cfg['lora']['r'], lora_alpha=cfg['lora']['alpha'], lora_dropout=cfg['lora']['dropout'],
        target_modules=['q_proj', 'v_proj']))
    clip, _ = open_clip.create_model_from_pretrained('hf-hub:'+cfg['biomedclip'], cache_dir=biomedclip_cache)
    encoder = BiomedCLIPPatchEncoder(clip.visual.trunk)
    del clip
    memory = CTMemory(encoder)
    model = SAIVRModel(decoder, tokenizer, memory, anatomies=cfg['anatomies'],
        global_queries=cfg['global_queries'], anatomy_queries=cfg['anatomy_queries'],
        pavr=cfg['pavr'], tag_parser=cfg['tag_parser'])
    model.checkpoint_info = load_weights(model, checkpoint)
    if cfg['precision'] == 'bfloat16': model = model.to(dtype=torch.bfloat16)
    elif cfg['precision'] != 'mixed_fp32_fp16': raise ValueError('Unknown precision')
    model.release_config = cfg
    return model.to(device).eval()
