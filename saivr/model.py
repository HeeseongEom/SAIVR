# SPDX-License-Identifier: Apache-2.0
# Modified for the SAIVR modular release, December 2026; see NOTICE.
"""SAIVR module: caller supplies decoder, tokenizer, CT memory and tensors.

No dataset, optimizer, Trainer, or training/test entrypoint is defined here.
The generate_report method implements the paper's online anatomy routing.
"""
import re
import torch
from torch import nn
from .pavr import PAVR, VisualBlock

CHEST_ANATOMIES = ('abdomen', 'bone', 'breast', 'esophagus', 'heart', 'lung',
                  'mediastinum', 'pleura', 'thyroid', 'trachea and bronchie')
AMOS_ANATOMIES = ('chest', 'abdomen', 'pelvis')
IMAGE_START = '<|reserved_special_token_0|>'
IMAGE_END = '<|reserved_special_token_1|>'
IMAGE_PAD = '<|reserved_special_token_2|>'
INSTRUCTION = ('Given this chest CT scan, generate a comprehensive medical report for each '
               'anatomical region. For each region, first write the region name followed by a '
               'colon, then describe the findings for that region.')

class SAIVRModel(nn.Module):
    def __init__(self, decoder, tokenizer, memory, anatomies=CHEST_ANATOMIES,
                 global_queries=4, anatomy_queries=4, dim=768, llm_dim=None,
                 pavr=False, tag_parser='token_suffix'):
        super().__init__()
        self.decoder, self.tokenizer, self.memory = decoder, tokenizer, memory
        self.anatomies = tuple(anatomies)
        if not self.anatomies or len(set(self.anatomies)) != len(self.anatomies):
            raise ValueError('Anatomy vocabulary must be nonempty and unique')
        if global_queries < 1 or anatomy_queries < 1:
            raise ValueError('Query counts must be positive')
        self.num_global_queries, self.num_anatomy_queries = global_queries, anatomy_queries
        self.llm_dim = llm_dim or decoder.get_input_embeddings().weight.shape[1]
        self.global_queries = nn.Parameter(torch.randn(1, global_queries, dim) * .02)
        self.anatomy_queries = nn.Parameter(torch.randn(len(anatomies), anatomy_queries, dim) * .02)
        self.projector = nn.Sequential(nn.Linear(dim, self.llm_dim))
        self.pavr = pavr
        if tag_parser not in ('token_suffix', 'text_colon'):
            raise ValueError('tag_parser must be token_suffix or text_colon')
        self.tag_parser = tag_parser
        self.image_pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        if len(tokenizer.encode(IMAGE_PAD, add_special_tokens=False)) != 1:
            raise ValueError('Tokenizer must register the visual pad as one token')

    def _tokens(self, queries, memory):
        x = self.memory.region_tokens(queries, memory)
        return self.projector(x.to(self.projector[0].weight.dtype)).reshape(-1, self.llm_dim)

    def global_tokens(self, memory):
        return self._tokens(self.global_queries, memory)

    def anatomy_tokens(self, anatomy_ids, memory):
        ids = torch.as_tensor(anatomy_ids, device=self.anatomy_queries.device, dtype=torch.long)
        return self._tokens(self.anatomy_queries[ids], memory)

    def prompt_ids(self, instruction=INSTRUCTION):
        text = ('The global information is provided as the context: '
                + IMAGE_START + IMAGE_PAD * self.num_global_queries + IMAGE_END + '. ' + instruction)
        return self.tokenizer(text, return_tensors='pt')['input_ids']

    def forward(self, input_ids, attention_mask, labels, slices, anatomy_ids, tag_starts=None):
        """Teacher-forced LM loss on caller-assembled interleaved sequences.

        input_ids contains global slots first, then Ka slots after each GT tag.
        anatomy_ids and tag_starts are per-example lists in occurrence order.
        labels must be -100 for visual/prompt/padding slots. tag_starts refers
        to each tag's FIRST token in the multimodal sequence (not plain text).
        """
        embeddings = self.decoder.get_input_embeddings()(input_ids).clone()
        blocks = []
        for bi in range(input_ids.shape[0]):
            memory = self.memory.encode(slices[bi])
            ids = anatomy_ids[bi]
            if not ids:
                visual = self.global_tokens(memory)
            else:
                visual = torch.cat((self.global_tokens(memory), self.anatomy_tokens(ids, memory)))
            pos = input_ids[bi].eq(self.image_pad_id).nonzero(as_tuple=True)[0]
            if len(pos) != len(visual):
                raise ValueError('Visual placeholder count does not match query allocation')
            if labels is not None and not labels[bi, pos].eq(-100).all():
                raise ValueError('Visual positions must be ignored by the LM loss')
            embeddings[bi, pos] = visual.to(embeddings.dtype)
            row = []
            if self.pavr:
                if tag_starts is None or len(tag_starts[bi]) != len(ids):
                    raise ValueError('PAVR requires one tag start per anatomy block')
                for i in range(len(ids)):
                    ps = pos[self.num_global_queries+i*self.num_anatomy_queries:
                             self.num_global_queries+(i+1)*self.num_anatomy_queries]
                    if int(ps[-1]-ps[0]+1) != len(ps):
                        raise ValueError('Anatomy visual blocks must be contiguous')
                    stop = int(tag_starts[bi][i+1]) if i+1<len(ids) else input_ids.shape[1]
                    row.append(VisualBlock(int(ps[0]), len(ps), stop))
            blocks.append(row)
        mask = PAVR.attention_mask(attention_mask, blocks, embeddings.dtype) if self.pavr else attention_mask
        output = self.decoder(inputs_embeds=embeddings, attention_mask=mask, labels=labels, use_cache=False)
        if labels is not None:
            output.loss = output.loss + 0 * (self.global_queries.sum() + self.anatomy_queries.sum())
        return output

    @torch.no_grad()
    def generate_report(self, slices, max_new_tokens=2048, prompt_ids=None, pavr=None):
        """Greedy, batch-one decoding. Input slices is (S,3,224,224).

        A query bank is inserted at most once per anatomy, matching the released
        checkpoint's inference policy. No reference report or GT tags are used.
        """
        use_pavr = self.pavr if pavr is None else pavr
        device = self.global_queries.device
        prompt = self.prompt_ids().to(device) if prompt_ids is None else prompt_ids.to(device)
        if prompt.shape[0] != 1:
            raise ValueError('Cached report generation supports batch size one')
        embed = self.decoder.get_input_embeddings()
        memory = self.memory.encode(slices)
        inputs = embed(prompt).clone()
        pos = prompt[0].eq(self.image_pad_id).nonzero(as_tuple=True)[0]
        if len(pos) != self.num_global_queries:
            raise ValueError('Prompt must contain exactly Kg global slots')
        inputs[0, pos] = self.global_tokens(memory).to(inputs.dtype)
        out = self.decoder(inputs_embeds=inputs, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
        next_position, old_start, old_length = prompt.shape[1], 0, 0
        suffixes = [(self.tokenizer(prefix, add_special_tokens=False)['input_ids'], i)
                    for i, name in enumerate(self.anatomies) for prefix in (f'{name}: ', f' {name}: ')]
        suffixes.sort(key=lambda x: len(x[0]), reverse=True)
        generated, routed = [], set()
        finish = 'length'
        for _ in range(max_new_tokens):
            token = int(logits.argmax(-1).item())
            if token == self.tokenizer.eos_token_id:
                finish = 'eos'; break
            generated.append(token)
            kw = {'position_ids': torch.tensor([[next_position]], device=device)} if use_pavr else {}
            next_position += 1
            out = self.decoder(inputs_embeds=embed(torch.tensor([[token]], device=device)),
                               past_key_values=past, use_cache=True, **kw)
            past, logits = out.past_key_values, out.logits[:, -1]
            matched = None
            if self.tag_parser == 'text_colon':
                alt = '|'.join(sorted(map(re.escape, self.anatomies), key=len, reverse=True))
                m = re.search(r'(?<![A-Za-z])(' + alt + r'):\s*$',
                              self.tokenizer.decode(generated, skip_special_tokens=True), re.I)
                if m:
                    i = self.anatomies.index(m.group(1).lower())
                    if i not in routed: matched = i
            else:
                for suffix, i in suffixes:
                    if i not in routed and len(generated) >= len(suffix) and generated[-len(suffix):] == suffix:
                        matched = i; break
            if matched is None: continue
            if use_pavr:
                past = PAVR.to_legacy(past)
                if old_length: past = PAVR.evict(past, old_start, old_length)
            visual = self.anatomy_tokens([matched], memory).unsqueeze(0).to(inputs.dtype)
            kw = {}
            if use_pavr:
                old_start, old_length = PAVR.cache_length(past), visual.shape[1]
                kw['position_ids'] = torch.arange(next_position, next_position+old_length, device=device).unsqueeze(0)
            next_position += visual.shape[1]
            out = self.decoder(inputs_embeds=visual, past_key_values=past, use_cache=True, **kw)
            past, logits = out.past_key_values, out.logits[:, -1]
            routed.add(matched)
        self.last_generation = dict(finish_reason=finish, text_tokens=len(generated),
                                    routed_anatomies=[self.anatomies[i] for i in sorted(routed)], pavr=use_pavr)
        return re.sub(r'\s+', ' ', self.tokenizer.decode(generated, skip_special_tokens=True)).strip()
