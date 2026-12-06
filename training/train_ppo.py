#!/usr/bin/env python3
"""PPO for the LLM charging policy (head-only or LoRA), optionally starting from an SFT checkpoint.

Reward per decision (ChargingEnv): reject 0; a charger that violates a hard constraint
-violation_penalty (the driver refuses, the charger stays free); a feasible charger
1 + lam * (2 * satisfaction - 1). Busy chargers are masked; --symbolic-mask also masks
hard-constraint violations (ablation). Advantages: GAE over each day.

  python train_ppo.py --mode lora --out runs/ppo_lora                       # from scratch
  python train_ppo.py --init-from runs/sft_lora/best --iterations 60 --critic-warmup 5 \
      --ent-coef 0 --ent-coef-final 0 --lr 1e-5 --out runs/ppo_lora_from_sft  # starting from SFT

Stability safeguards (on by default):
  --eval-at-start     evaluate on dev before the first update, so `best` can be the starting policy
  --target-kl X       stop this iteration's updates once the approximate KL to the rollout policy > 1.5 X
  --value-detach      the value head reads detached features: value gradients do not move LoRA
  --ent-coef-final X  anneal the entropy bonus linearly from --ent-coef to X
  --patience N        stop after N dev evaluations without improvement
Other options:
  --critic-warmup N   the first N iterations train only the value head (e.g. after SFT, whose value head is random)
  --with-replacement  every iteration plays --episodes-per-iter days, repeating days when
                      --max-train-episodes is small (data-size curve: only the number of distinct days changes)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from common import load_episodes, set_seed, write_csv
from model import PolicyModel
from rollout import run_policy, stratified_subset
from train_sft import add_common_args, build_model, env_kwargs, evaluate


def rollout_policy(model, keep_features):
    """Sample actions; in head mode also keep the (frozen) backbone features for the update."""
    def fn(prompts, envs):
        batch = model.encode(prompts)
        with torch.no_grad():
            opt_h, fin_h = model.features(batch)
            logits, values = model.heads(opt_h, fin_h, batch['legal'])
        dist = torch.distributions.Categorical(logits=logits)
        opts = dist.sample()
        out = {'options': opts.tolist(), 'logp': dist.log_prob(opts).tolist(), 'value': values.tolist()}
        if keep_features:
            out['opt_h'] = list(opt_h.half().cpu())
            out['fin_h'] = list(fin_h.half().cpu())
            out['legal'] = list(batch['legal'].cpu())
        return out
    return fn


def gae(steps, gamma, lam, scale):
    """Advantages and value targets for one episode (values are predicted in units of `scale`)."""
    adv, last = [0.] * len(steps), 0.
    for t in reversed(range(len(steps))):
        v = steps[t]['value'] * scale
        nv = steps[t + 1]['value'] * scale if t + 1 < len(steps) else 0.
        delta = steps[t]['reward'] + gamma * nv - v
        last = delta + gamma * lam * last
        adv[t] = last
    for t, s in enumerate(steps):
        s['adv'] = adv[t]
        s['ret'] = (adv[t] + s['value'] * scale) / scale


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument('--init-from', help='checkpoint folder (e.g. runs/sft_lora/best); its model settings are used')
    p.add_argument('--max-train-episodes', type=int)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--episodes-per-iter', type=int, default=8)
    p.add_argument('--ppo-epochs', type=int, default=2)
    p.add_argument('--minibatch', type=int, default=32, help='32 peaks at ~11 GB with LoRA on a 1.5B model')
    p.add_argument('--lr', type=float, default=5e-5, help='LoRA learning rate')
    p.add_argument('--head-lr', type=float, default=3e-4)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--vf-coef', type=float, default=.5)
    p.add_argument('--ent-coef', type=float, default=.01)
    p.add_argument('--gamma', type=float, default=.995)
    p.add_argument('--gae-lambda', type=float, default=.95)
    p.add_argument('--value-scale', type=float, default=10., help='value head predicts return / value_scale')
    p.add_argument('--max-grad-norm', type=float, default=1.)
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--eval-at-start', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--target-kl', type=float, default=.02, help='0 disables the limit')
    p.add_argument('--value-detach', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--critic-warmup', type=int, default=0)
    p.add_argument('--ent-coef-final', type=float, default=.001)
    p.add_argument('--patience', type=int, default=10, help='0 disables early stopping')
    p.add_argument('--data-seed', type=int,
                   help='seed that picks the --max-train-episodes days (default: --seed). Fix it to vary only the '
                        'training randomness across seeds, on the same days as the SFT curve (data seed 0)')
    p.add_argument('--with-replacement', action='store_true',
                   help='draw the episodes of an iteration with replacement, so every iteration plays '
                        '--episodes-per-iter days even when --max-train-episodes is smaller (data-size curve)')
    a = p.parse_args(argv)
    a.target_kl = a.target_kl or None          # 0 -> no KL limit
    a.patience = a.patience or None            # 0 -> no early stopping
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.init_from:
        model, info = PolicyModel.load(a.init_from)
        a.model = model.cfg['model_name']
        for k in ('mode', 'quant', 'feature_layer', 'head_hidden', 'lora_r', 'lora_alpha', 'max_length'):
            setattr(a, k, model.cfg[k])
        prev = info.get('args', {})          # keep the observation/constraint setting the policy was trained with
        for k in ('text_source', 'symbolic_mask', 'show_service_time'):
            if k in prev and getattr(a, k) != prev[k]:
                print(f'note: {k}={getattr(a, k)} differs from the checkpoint ({prev[k]})')
        print(f'Initialised from {a.init_from} ({info.get("method")}, mode {model.cfg["mode"]})')
    else:
        model = build_model(a)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=2))
    head_only = model.cfg['mode'] == 'head'
    extra = {'method': 'ppo', 'args': vars(a)}

    train_eps = load_episodes('train', a.locations, a.difficulties, a.text_source, a.max_train_episodes,
                              a.seed if a.data_seed is None else a.data_seed)
    dev_eps = stratified_subset(load_episodes('dev', a.locations, a.difficulties, a.text_source), a.eval_per_group)
    print(f'{len(train_eps)} train episodes, {len(dev_eps)} dev episodes for evaluation')

    groups = [{'params': list(model.heads.parameters()), 'lr': a.head_lr}]
    if not head_only:
        groups.append({'params': [q for q in model.backbone.parameters() if q.requires_grad], 'lr': a.lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.)
    rng = random.Random(a.seed)
    log = open(out / 'log.jsonl', 'a')
    best, since_best = -math.inf, 0

    def dev_eval(it):
        """Evaluate on dev, keep the best checkpoint; returns True when patience is used up."""
        nonlocal best, since_best
        rows, table = evaluate(model, dev_eps, a)
        overall = table[-1]
        ev = {'iter': it, 'dev': {k: overall[k] for k in ('acceptance', 'violation_rate', 'reward_requests',
                                                           'return_per_request', 'share_of_oracle')}}
        print('  dev:', ev['dev'], flush=True)
        log.write(json.dumps(ev) + '\n')
        log.flush()
        if overall['return_per_request'] > best:
            best, since_best = overall['return_per_request'], 0
            model.save(out / 'best', extra)
            write_csv(out / 'best_dev_summary.csv', table)
        else:
            since_best += 1
        model.save(out / 'last', extra)
        return a.patience is not None and since_best >= a.patience

    if a.eval_at_start:
        dev_eval(0)

    for it in range(1, a.iterations + 1):
        t0 = time.time()
        model.eval()
        eps = [rng.choice(train_eps) for _ in range(a.episodes_per_iter)] if a.with_replacement else \
            rng.sample(train_eps, min(a.episodes_per_iter, len(train_eps)))
        envs, trans = run_policy(rollout_policy(model, head_only), eps, env_kwargs(a), a.batch_size,
                                 a.show_service_time, record=True)
        for steps in trans:
            gae(steps, a.gamma, a.gae_lambda, a.value_scale)
        steps = [s for ep_steps in trans for s in ep_steps]
        adv = torch.tensor([s['adv'] for s in steps])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for s, v in zip(steps, adv.tolist()):
            s['adv_n'] = v
        t_roll = time.time() - t0

        model.train()
        stats = {'pg': [], 'vf': [], 'ent': [], 'kl': [], 'kl3': [], 'clip': []}
        dev = model.device
        warmup = it <= a.critic_warmup               # only the value head learns
        ent_coef = a.ent_coef if a.ent_coef_final is None else \
            a.ent_coef + (a.ent_coef_final - a.ent_coef) * (it - 1) / max(a.iterations - 1, 1)
        updates, kl_stop = 0, False
        for _ in range(a.ppo_epochs):
            if kl_stop:
                break
            order = list(range(len(steps)))
            rng.shuffle(order)
            for s in range(0, len(order), a.minibatch):
                mb = [steps[i] for i in order[s:s + a.minibatch]]
                if head_only:
                    k = max(x['opt_h'].shape[0] for x in mb)
                    opt_h = torch.stack([torch.nn.functional.pad(x['opt_h'], (0, 0, 0, k - x['opt_h'].shape[0]))
                                         for x in mb]).to(dev).float()
                    legal = torch.stack([torch.nn.functional.pad(x['legal'], (0, k - x['legal'].shape[0]))
                                         for x in mb]).to(dev)
                    fin_h = torch.stack([x['fin_h'] for x in mb]).to(dev).float()
                    logits, values = model.heads(opt_h, fin_h, legal)
                else:
                    batch = model.encode([x['prompt'] for x in mb])
                    opt_h, fin_h = model.features(batch)
                    if a.value_detach or warmup:     # value gradients must not move the LoRA backbone
                        fin_h = fin_h.detach()
                    logits, values = model.heads(opt_h, fin_h, batch['legal'])
                dist = torch.distributions.Categorical(logits=logits)
                act = torch.tensor([x['option'] for x in mb], device=dev)
                logp = dist.log_prob(act)
                old = torch.tensor([x['logp'] for x in mb], device=dev)
                A = torch.tensor([x['adv_n'] for x in mb], device=dev)
                R = torch.tensor([x['ret'] for x in mb], device=dev)
                ratio = torch.exp(logp - old)
                pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                vf = ((values - R) ** 2).mean()
                ent = dist.entropy().mean()
                loss = a.vf_coef * vf if warmup else pg + a.vf_coef * vf - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), a.max_grad_norm)
                opt.step()
                updates += 1
                kl3 = ((ratio - 1) - torch.log(ratio)).mean().item()     # >= 0, unbiased KL estimate
                stats['pg'].append(pg.item())
                stats['vf'].append(vf.item())
                stats['ent'].append(ent.item())
                stats['kl'].append((old - logp).mean().item())
                stats['kl3'].append(kl3)
                stats['clip'].append(((ratio - 1).abs() > a.clip).float().mean().item())
                if a.target_kl is not None and not warmup and kl3 > 1.5 * a.target_kl:
                    kl_stop = True
                    break
        summ = [e.summary() for e in envs]
        rec = {'iter': it, 'steps': len(steps),
               'train_return_per_request': float(np.mean([x['return_per_request'] for x in summ])),
               'train_acceptance': float(np.mean([x['acceptance'] for x in summ])),
               'train_violation_rate': float(np.mean([x['violation_rate'] for x in summ])),
               **{k: float(np.mean(v)) for k, v in stats.items()},
               'updates': updates, 'kl_stop': kl_stop, 'critic_warmup': warmup, 'ent_coef': ent_coef,
               'rollout_s': round(t_roll, 1), 'iter_s': round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if it % a.eval_every == 0 or it == a.iterations:
            if dev_eval(it):
                print(f'Early stop at iteration {it}: no dev improvement in {a.patience} evaluations', flush=True)
                log.write(json.dumps({'iter': it, 'early_stop': True}) + '\n')
                break
    print(f'Done. Best dev return/request {best:.4f}; checkpoints in {out}/best and {out}/last')


if __name__ == '__main__':
    main()
