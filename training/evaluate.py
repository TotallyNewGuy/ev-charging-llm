#!/usr/bin/env python3
"""Evaluate a trained checkpoint (SFT or PPO) or a reference policy on a split, closed loop.

Writes episodes.csv (one row per episode) and summary.csv (per location x difficulty and ALL), with
greedy and oracle on the very same episodes next to the policy, and violation rates split by the
request's text source (LLM text vs template fallback).

  python evaluate.py --checkpoint runs/sft_lora/best --out results/sft_lora
  python evaluate.py --baseline greedy --out results/greedy
  python compare.py results/*                     # one table across methods
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import episode_metrics, load_episodes, set_seed, write_csv
from rollout import compare_table, evaluation_rows, run_policy, stratified_subset


class ReplayEnv:
    """Stands in for ChargingEnv when a reference policy's actions are already known."""

    def __init__(self, ep, actions, lam, penalty):
        from common import feasible
        by_id = {int(c['charger_id']): c for c in ep['chargers']}
        self.ep, self.users, self.actions = ep, ep['requests'], actions
        self.outcomes = ['reject' if x < 0 else ('accept' if feasible(u, by_id[x]) else 'violation')
                         for u, x in zip(self.users, actions)]
        self._summary = episode_metrics(ep, actions, lam, penalty)

    def summary(self):
        return self._summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--checkpoint', help='folder with config.json, heads.pt (and adapter/)')
    src.add_argument('--baseline', choices=('greedy', 'oracle_requests', 'oracle_hours', 'oracle_energy'))
    p.add_argument('--split', default='test')
    p.add_argument('--per-group', type=int, help='only this many episodes per location x difficulty')
    p.add_argument('--text-source', choices=('llm', 'template'), help='default: as trained')
    p.add_argument('--symbolic-mask', choices=('on', 'off'), help='default: as trained')
    p.add_argument('--locations', nargs='+')
    p.add_argument('--difficulties', nargs='+')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.checkpoint:
        from model import PolicyModel
        from train_sft import model_policy
        model, info = PolicyModel.load(a.checkpoint)
        targs = info.get('args', {})
        text_source = a.text_source or targs.get('text_source', 'llm')
        symbolic = (a.symbolic_mask == 'on') if a.symbolic_mask else targs.get('symbolic_mask', False)
        lam, penalty = targs.get('lam', .2), targs.get('violation_penalty', 1.)
        show = targs.get('show_service_time', False)
        name = f"{info.get('method', 'model')}-{model.cfg['mode']}"
        # by default, test on the groups the checkpoint was trained on (per-group models stay per group)
        a.locations = a.locations or targs.get('locations')
        a.difficulties = a.difficulties or targs.get('difficulties')
    else:
        text_source, symbolic, lam, penalty, name = a.text_source or 'llm', False, .2, 1., a.baseline
    episodes = load_episodes(a.split, a.locations, a.difficulties, text_source)
    if a.per_group:
        episodes = stratified_subset(episodes, a.per_group, a.seed)

    if a.checkpoint:
        model.eval()
        env_kw = dict(lam=lam, violation_penalty=penalty, symbolic_mask=symbolic)
        envs, _ = run_policy(model_policy(model), episodes, env_kw, a.batch_size, show)
    else:
        import json as _json
        from common import TEXT_ROOT
        col = 'greedy_action' if a.baseline == 'greedy' else f'{a.baseline}_action'
        acts = {}                                   # episode uid -> actions in request order
        for loc, lev in {(e['location'], e['difficulty']) for e in episodes}:
            with open(TEXT_ROOT / loc / lev / f'{a.split}.jsonl', encoding='utf-8') as f:
                for line in f:
                    r = _json.loads(line)
                    acts.setdefault(r['episode_uid'], []).append(r[col])
        envs = [ReplayEnv(ep, acts[ep['uid']], lam, penalty) for ep in episodes]

    rows = evaluation_rows(envs, a.split)
    table = compare_table(rows)
    write_csv(out / 'episodes.csv', rows)
    write_csv(out / 'summary.csv', table)
    (out / 'meta.json').write_text(json.dumps({'name': name, 'checkpoint': a.checkpoint, 'baseline': a.baseline,
                                               'split': a.split, 'text_source': text_source,
                                               'symbolic_mask': symbolic, 'episodes': len(episodes),
                                               'locations': a.locations, 'difficulties': a.difficulties}, indent=2))
    print(f'{name} on {a.split} ({len(episodes)} episodes, text={text_source}, symbolic_mask={symbolic})')
    for r in table:
        print({k: r[k] for k in ('location', 'difficulty', 'acceptance', 'violation_rate', 'reward_requests',
                                 'share_of_oracle', 'greedy_reward_requests')})


if __name__ == '__main__':
    main()
