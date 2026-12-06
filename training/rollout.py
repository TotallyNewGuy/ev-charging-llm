"""Closed-loop rollouts (many episodes in lockstep, batched model calls) and their evaluation rows."""
from __future__ import annotations

import csv
from collections import Counter

from common import TEXT_ROOT, ChargingEnv, render_state


def run_policy(policy_fn, episodes, env_kw, batch_size=16, show_service_time=False, record=False):
    """Play every episode with `policy_fn(prompts, envs) -> dict(options=[...], **per-step extras)`.

    prompts are (text, option_end_chars, legal_mask) tuples. With record=True, every step is kept as
    {'prompt', 'option', 'reward', **extras} for PPO. Returns (envs, transitions per episode).
    """
    envs = [ChargingEnv(ep, **env_kw) for ep in episodes]
    trans = [[] for _ in envs]
    active = list(range(len(envs)))
    while active:
        for s in range(0, len(active), batch_size):
            chunk = active[s:s + batch_size]
            prompts = [(*render_state(envs[i], show_service_time), envs[i].legal_mask()) for i in chunk]
            out = policy_fn(prompts, [envs[i] for i in chunk])
            for k, i in enumerate(chunk):
                opt = out['options'][k]
                r = envs[i].step(opt)
                if record:
                    step = {'prompt': prompts[k], 'option': opt, 'reward': r}
                    step.update({key: v[k] for key, v in out.items() if key != 'options'})
                    trans[i].append(step)
        active = [i for i in active if not envs[i].done]
    return envs, trans


def evaluation_rows(envs, split):
    """One metrics row per episode, plus decision counts split by the request's text source."""
    rows = []
    for env in envs:
        ep = env.ep
        row = {'episode_uid': ep['uid'], 'location': ep['location'], 'difficulty': ep['difficulty'],
               'split': split, **env.summary()}
        oracle = ep['oracle']['requests']
        row['oracle_agreement'] = sum(a == b for a, b in zip(env.actions, oracle)) / len(oracle)
        c = Counter()
        for u, o in zip(env.users, env.outcomes):
            c[(u['text_source'], 'n')] += 1
            c[(u['text_source'], o)] += 1
        for src in ('llm', 'template'):
            row[f'{src}_requests'] = c[(src, 'n')]
            row[f'{src}_violations'] = c[(src, 'violation')]
            row[f'{src}_accepts'] = c[(src, 'accept')]
        rows.append(row)
    return rows


def baseline_rows(episode_uids):
    """Greedy and oracle metrics of the same episodes, from llm_text_dataset/episode_metrics.csv."""
    keep = set(episode_uids)
    with open(TEXT_ROOT / 'episode_metrics.csv', encoding='utf-8') as f:
        return {r['episode_uid']: r for r in csv.DictReader(f) if r['episode_uid'] in keep}


def compare_table(rows, keys=('location', 'difficulty')):
    """Per-group means of the policy next to greedy and oracle_requests on the very same episodes."""
    from collections import defaultdict
    base = baseline_rows([r['episode_uid'] for r in rows])
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    groups[tuple('ALL' for _ in keys)] = list(rows)
    out = []
    for g, rs in groups.items():
        b = [base[r['episode_uid']] for r in rs]
        mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
        n_llm = sum(r['llm_requests'] for r in rs)
        n_tpl = sum(r['template_requests'] for r in rs)
        row = dict(zip(keys, g))
        row.update({
            'episodes': len(rs),
            'acceptance': mean([r['acceptance'] for r in rs]),
            'violation_rate': mean([r['violation_rate'] for r in rs]),
            'reward_requests': mean([r['reward_requests'] for r in rs]),
            'return_per_request': mean([r['return_per_request'] for r in rs]),
            'greedy_reward_requests': mean([float(x['greedy_reward_requests']) for x in b]),
            'oracle_reward_requests': mean([float(x['oracle_requests_reward_requests']) for x in b]),
            'oracle_agreement': mean([r['oracle_agreement'] for r in rs]),
            'violation_rate_llm_text': round(sum(r['llm_violations'] for r in rs) / n_llm, 4) if n_llm else None,
            'violation_rate_template_text': round(sum(r['template_violations'] for r in rs) / n_tpl, 4) if n_tpl else None,
        })
        row['share_of_oracle'] = (round(row['reward_requests'] / row['oracle_reward_requests'], 4)
                                  if row['oracle_reward_requests'] else None)
        out.append(row)
    return sorted(out, key=lambda r: tuple('~' if v == 'ALL' else v for v in (r[k] for k in keys)))


def stratified_subset(episodes, per_group, seed=0):
    """A fixed small evaluation subset: `per_group` episodes from every location x difficulty."""
    import random
    from collections import defaultdict
    rng = random.Random(seed)
    groups = defaultdict(list)
    for ep in episodes:
        groups[(ep['location'], ep['difficulty'])].append(ep)
    out = []
    for k in sorted(groups):
        out += rng.sample(groups[k], min(per_group, len(groups[k])))
    return out
