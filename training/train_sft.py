#!/usr/bin/env python3
"""Supervised imitation of the MILP oracle (behaviour cloning) with a head-only or LoRA LLM policy.

States come from replaying the oracle's own schedule (charger occupancy follows its earlier
decisions); the label is the oracle's option at that state. These are hindsight labels: the oracle
sometimes rejects to keep a charger for a later request it already knows about.

  python train_sft.py --mode head --out runs/sft_head
  python train_sft.py --mode lora --out runs/sft_lora
  python train_sft.py --mode lora --max-train-episodes 20 --out runs/sft_lora_ep20     # learning curve
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import load_episodes, oracle_states, render_state, set_seed, write_csv
from model import PolicyModel
from rollout import compare_table, evaluation_rows, run_policy, stratified_subset

HERE = Path(__file__).resolve().parent


def add_common_args(p):
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--mode', choices=('head', 'lora'), default='head')
    p.add_argument('--quant', choices=('4bit', 'bf16', 'fp32'), default='4bit')
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--lora-alpha', type=int, default=32)
    p.add_argument('--feature-layer', type=int, default=-1, help='-1 = last layer (head mode may prefer a middle layer)')
    p.add_argument('--head-hidden', type=int, default=256)
    p.add_argument('--max-length', type=int, default=1024)
    p.add_argument('--text-source', choices=('llm', 'template'), default='llm')
    p.add_argument('--symbolic-mask', action='store_true',
                   help='ablation: also mask chargers that violate the hard constraints (ground truth)')
    p.add_argument('--show-service-time', action='store_true', help='list each charger\'s service time in the prompt')
    p.add_argument('--lam', type=float, default=.2, help='satisfaction weight in the reward')
    p.add_argument('--violation-penalty', type=float, default=1.)
    p.add_argument('--locations', nargs='+')
    p.add_argument('--difficulties', nargs='+')
    p.add_argument('--eval-per-group', type=int, default=3, help='dev episodes per location x difficulty for evaluation')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)


def build_model(a):
    return PolicyModel(a.model, mode=a.mode, quant=a.quant, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
                       feature_layer=a.feature_layer, head_hidden=a.head_hidden, max_length=a.max_length)


def env_kwargs(a):
    return dict(lam=a.lam, violation_penalty=a.violation_penalty, symbolic_mask=a.symbolic_mask)


def model_policy(model, sample=False):
    def fn(prompts, envs):
        batch = model.encode(prompts)
        with torch.no_grad():
            logits, values = model(batch)
        if sample:
            dist = torch.distributions.Categorical(logits=logits)
            opts = dist.sample()
            logp = dist.log_prob(opts)
        else:
            opts = logits.argmax(-1)
            logp = torch.log_softmax(logits, -1).gather(1, opts[:, None]).squeeze(1)
        return {'options': opts.tolist(), 'logp': logp.tolist(), 'value': values.tolist()}
    return fn


def evaluate(model, episodes, a, split='dev'):
    model.eval()
    envs, _ = run_policy(model_policy(model), episodes, env_kwargs(a), a.batch_size, a.show_service_time)
    rows = evaluation_rows(envs, split)
    return rows, compare_table(rows)


def oracle_dataset(episodes, a, oracle_mode):
    prompts, labels = [], []
    for ep in episodes:
        for env, opt in oracle_states(ep, oracle_mode, **env_kwargs(a)):
            text, ends = render_state(env, a.show_service_time)
            prompts.append((text, ends, env.legal_mask()))
            labels.append(opt)
    return prompts, torch.tensor(labels)


@torch.no_grad()
def cached_features(model, prompts, a, key_parts):
    """Backbone features of every state (head mode only), cached on disk by content hash."""
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()[:16]
    path = HERE / 'cache' / f'features_{key}.pt'
    if path.is_file():
        print(f'Using cached features {path}')
        return torch.load(path)
    model.eval()
    opt_all, fin_all, legal_all = [], [], []
    t0 = time.time()
    for s in range(0, len(prompts), a.batch_size):
        batch = model.encode(prompts[s:s + a.batch_size])
        o, f = model.features(batch)
        opt_all.append(o.half().cpu())
        fin_all.append(f.half().cpu())
        legal_all.append(batch['legal'].cpu())
        if s // a.batch_size % 200 == 0:
            done = s + len(batch['legal'])
            print(f'  features {done}/{len(prompts)}  {done / (time.time() - t0):.1f} states/s', flush=True)
    k = max(x.shape[1] for x in opt_all)
    pad = lambda x, v=0: F.pad(x, (0, 0, 0, k - x.shape[1]) if x.dim() == 3 else (0, k - x.shape[1]), value=v)  # noqa: E731
    feats = {'opt': torch.cat([pad(x) for x in opt_all]), 'fin': torch.cat(fin_all),
             'legal': torch.cat([pad(x, False) for x in legal_all])}
    path.parent.mkdir(exist_ok=True)
    torch.save(feats, path)
    return feats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--oracle-mode', choices=('requests', 'hours', 'energy'), default='requests',
                   help='which oracle labels to imitate (requests matches the default RL reward)')
    p.add_argument('--max-train-episodes', type=int, help='few-shot learning curve: train on this many episodes')
    p.add_argument('--epochs', type=float, help='default: 5 for head, 3 for lora')
    p.add_argument('--lr', type=float, help='LoRA learning rate (default 2e-4)')
    p.add_argument('--head-lr', type=float, default=1e-3)
    p.add_argument('--head-batch-size', type=int, default=256, help='head mode: batch over cached features')
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--eval-every', type=int, default=1000, help='optimizer steps between dev evaluations (lora)')
    a = p.parse_args(argv)
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=2))
    epochs = a.epochs or (5 if a.mode == 'head' else 3)

    train_eps = load_episodes('train', a.locations, a.difficulties, a.text_source, a.max_train_episodes, a.seed)
    dev_eps = stratified_subset(load_episodes('dev', a.locations, a.difficulties, a.text_source), a.eval_per_group)
    prompts, labels = oracle_dataset(train_eps, a, a.oracle_mode)
    print(f'{len(train_eps)} train episodes -> {len(prompts)} oracle states; '
          f'reject share {(labels == torch.tensor([len(x[2]) - 1 for x in prompts])).float().mean():.3f}; '
          f'{len(dev_eps)} dev episodes for evaluation')

    model = build_model(a)
    extra = {'method': 'sft', 'args': vars(a)}
    log = open(out / 'log.jsonl', 'a')
    best = -math.inf

    def checkpoint(step):
        nonlocal best
        rows, table = evaluate(model, dev_eps, a)
        overall = table[-1]
        rec = {'step': step, **{k: overall[k] for k in ('acceptance', 'violation_rate', 'reward_requests',
                                                         'return_per_request', 'share_of_oracle')}}
        print('  dev:', rec, flush=True)
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if overall['return_per_request'] > best:
            best = overall['return_per_request']
            model.save(out / 'best', extra)
            write_csv(out / 'best_dev_summary.csv', table)
        model.train()

    if a.mode == 'head':
        feats = cached_features(model, prompts, a, dict(
            model=a.model, quant=a.quant, layer=a.feature_layer, text=a.text_source, symbolic=a.symbolic_mask,
            service=a.show_service_time, oracle=a.oracle_mode, uids=[e['uid'] for e in train_eps]))
        opt = torch.optim.AdamW(model.heads.parameters(), lr=a.head_lr, weight_decay=.01)
        model.heads.train()
        n = len(labels)
        for epoch in range(math.ceil(epochs)):
            perm = torch.randperm(n)
            tot, correct = 0., 0
            for s in range(0, n, a.head_batch_size):
                idx = perm[s:s + a.head_batch_size]
                dev = model.device
                logits, _ = model.heads(feats['opt'][idx].to(dev).float(), feats['fin'][idx].to(dev).float(),
                                        feats['legal'][idx].to(dev))
                loss = F.cross_entropy(logits, labels[idx].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
                correct += (logits.argmax(-1).cpu() == labels[idx]).sum().item()
            print(f'epoch {epoch + 1}: loss {tot / n:.4f}  train acc {correct / n:.3f}', flush=True)
            checkpoint(epoch + 1)
    else:
        lora_params = [p_ for n_, p_ in model.backbone.named_parameters() if p_.requires_grad]
        opt = torch.optim.AdamW([{'params': lora_params, 'lr': a.lr or 2e-4},
                                 {'params': model.heads.parameters(), 'lr': a.head_lr}], weight_decay=.01)
        total = int(epochs * len(labels) / (a.batch_size * a.grad_accum))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 50) * max(0., 1 - s / max(total, 1)))
        model.train()
        step, t0 = 0, time.time()
        perm = torch.randperm(len(labels)).tolist() * math.ceil(epochs)
        perm = perm[:total * a.batch_size * a.grad_accum]
        running = []
        for s in range(0, len(perm), a.batch_size):
            idx = perm[s:s + a.batch_size]
            batch = model.encode([prompts[i] for i in idx])
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, labels[idx].to(model.device)) / a.grad_accum
            loss.backward()
            running.append(loss.item() * a.grad_accum)
            if (s // a.batch_size + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 50 == 0:
                    print(f'step {step}/{total}: loss {sum(running) / len(running):.4f}  '
                          f'{(s + a.batch_size) / (time.time() - t0):.1f} states/s', flush=True)
                    running = []
                if step % a.eval_every == 0:
                    checkpoint(step)
        checkpoint(step)
    model.save(out / 'last', extra)
    print(f'Done. Best dev return/request {best:.4f}; checkpoints in {out}/best and {out}/last')


if __name__ == '__main__':
    main()
