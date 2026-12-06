"""LLM policy: a (frozen or LoRA-adapted) decoder backbone with an option-scoring head and a value head.

Option head ("pointer" head): score_j = MLP(hidden state at the last token of option line j), for
every charger line and the [R] reject line, so the action space follows the prompt and needs no
fixed output vocabulary. Value head: MLP(hidden state at the final token), used by PPO.

  mode='head'  backbone frozen, only the two heads train (the "train only the output head" setting)
  mode='lora'  LoRA adapters in the attention projections + the same heads
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

NEG = -1e9


class MLP(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Heads(nn.Module):
    def __init__(self, hidden, head_hidden):
        super().__init__()
        self.option = MLP(hidden, head_hidden)
        self.value = MLP(hidden, head_hidden)

    def forward(self, opt_h, fin_h, legal):
        logits = self.option(opt_h).masked_fill(~legal, NEG)
        return logits, self.value(fin_h)


def char_to_token(offsets, pos):
    """Index of the token whose character span contains `pos`."""
    for i, (a, b) in enumerate(offsets):
        if a <= pos < b:
            return i
    for i in range(len(offsets) - 1, -1, -1):  # fall back to the last token starting before pos
        if offsets[i][0] <= pos and offsets[i][1] > offsets[i][0]:
            return i
    raise ValueError(f'No token covers character {pos}')


class PolicyModel(nn.Module):
    def __init__(self, model_name, mode='head', quant='4bit', lora_r=16, lora_alpha=32, lora_dropout=.05,
                 lora_targets=('q_proj', 'k_proj', 'v_proj', 'o_proj'), feature_layer=-1, head_hidden=256,
                 gradient_checkpointing=True, max_length=1024):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.cfg = dict(model_name=model_name, mode=mode, quant=quant, lora_r=lora_r, lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout, lora_targets=list(lora_targets), feature_layer=feature_layer,
                        head_hidden=head_hidden, max_length=max_length)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = 'right'
        kw = {}
        if quant == '4bit':
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
            kw['device_map'] = {'': 0}
        dtype = torch.bfloat16 if (quant != 'fp32' and torch.cuda.is_available()) else torch.float32
        backbone = AutoModel.from_pretrained(model_name, dtype=dtype, **kw)
        if mode == 'lora':
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            if quant == '4bit':
                backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=gradient_checkpointing)
            elif gradient_checkpointing:
                backbone.gradient_checkpointing_enable()
                backbone.enable_input_require_grads()
            backbone = get_peft_model(backbone, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                           target_modules=list(lora_targets), bias='none'))
        else:
            for p in backbone.parameters():
                p.requires_grad_(False)
            backbone.eval()
        self.backbone = backbone
        self.heads = Heads(backbone.config.hidden_size, head_hidden)
        if quant != '4bit' and torch.cuda.is_available():
            self.backbone.to('cuda')
        self.heads.to(self.device)

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    # -------------------------------------------------------------- inputs

    def encode(self, prompts):
        """prompts: list of (text, option_end_chars, legal_mask). Returns a padded batch on device."""
        enc = self.tok([p[0] for p in prompts], return_offsets_mapping=True, padding=True,
                       truncation=True, max_length=self.cfg['max_length'], return_tensors='pt')
        k = max(len(p[1]) for p in prompts)
        opt_pos = torch.zeros(len(prompts), k, dtype=torch.long)
        legal = torch.zeros(len(prompts), k, dtype=torch.bool)
        for i, (text, ends, mask) in enumerate(prompts):
            offs = enc['offset_mapping'][i].tolist()
            for j, pos in enumerate(ends):
                opt_pos[i, j] = char_to_token(offs, pos)
            legal[i, :len(mask)] = torch.tensor(mask)
        fin_pos = enc['attention_mask'].sum(1) - 1
        dev = self.device
        return {'input_ids': enc['input_ids'].to(dev), 'attention_mask': enc['attention_mask'].to(dev),
                'opt_pos': opt_pos.to(dev), 'fin_pos': fin_pos.to(dev), 'legal': legal.to(dev)}

    # -------------------------------------------------------------- forward

    def features(self, batch):
        """Hidden states at the option positions [B, K, H] and at the final position [B, H] (float32)."""
        layer = self.cfg['feature_layer']
        grad = self.cfg['mode'] == 'lora' and self.training
        with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.bfloat16,
                                                          enabled=torch.cuda.is_available()):
            out = self.backbone(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                output_hidden_states=layer != -1)
            h = out.last_hidden_state if layer == -1 else out.hidden_states[layer]
        b = torch.arange(h.shape[0], device=h.device)
        opt_h = h[b[:, None], batch['opt_pos']].float()
        fin_h = h[b, batch['fin_pos']].float()
        return opt_h, fin_h

    def forward(self, batch, feats=None):
        """Masked option logits [B, K] and state values [B]. `feats` skips the backbone (cached features)."""
        opt_h, fin_h = feats if feats is not None else self.features(batch)
        return self.heads(opt_h, fin_h, batch['legal'])

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # -------------------------------------------------------------- checkpoints

    def save(self, path, extra=None):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.heads.state_dict(), path / 'heads.pt')
        if self.cfg['mode'] == 'lora':
            self.backbone.save_pretrained(path / 'adapter')
        (path / 'config.json').write_text(json.dumps({'model': self.cfg, **(extra or {})}, indent=2))

    @classmethod
    def load(cls, path, **override):
        """Rebuild from a checkpoint folder; LoRA weights are loaded into the adapters, heads restored."""
        path = Path(path)
        info = json.loads((path / 'config.json').read_text())
        cfg = {**info['model'], **override}
        model = cls(**cfg)
        if cfg['mode'] == 'lora':
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model.backbone, load_file(str(path / 'adapter' / 'adapter_model.safetensors')))
        model.heads.load_state_dict(torch.load(path / 'heads.pt', map_location=model.device))
        return model, info


@torch.no_grad()
def act(model, prompts, sample=False, temperature=1.):
    """Choose options for a list of prompts. Returns (options, log_probs, values) as python lists."""
    batch = model.encode(prompts)
    logits, values = model(batch)
    if sample:
        dist = torch.distributions.Categorical(logits=logits / temperature)
        opts = dist.sample()
        logp = dist.log_prob(opts)
    else:
        opts = logits.argmax(-1)
        logp = torch.log_softmax(logits, -1).gather(1, opts[:, None]).squeeze(1)
    return opts.tolist(), logp.tolist(), values.tolist()
