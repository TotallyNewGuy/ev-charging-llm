"""Shared pieces for every training method: data, the online environment, prompts and metrics.

All scoring comes from the dataset generator's scoring.py, so learned policies, the greedy rule and
the MILP oracle are judged by exactly the same definitions (satisfaction, assignment_reward).
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import os
import re

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent


def _hf_token_setup():
    """Use HF_TOKEN from the shell or from PROJECT/.env (only that key is read).

    With a token, it takes precedence over any saved (possibly expired) login. Without one,
    implicit tokens are disabled so an expired saved login cannot break public downloads.
    """
    env = PROJECT / '.env'
    if not os.environ.get('HF_TOKEN') and env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r'\s*(?:export\s+)?HF_TOKEN\s*=\s*(.*)', line)
            if m and m.group(1).strip().strip('"\''):
                os.environ['HF_TOKEN'] = m.group(1).strip().strip('"\'')
    if os.environ.get('HF_TOKEN'):
        os.environ.pop('HF_HUB_DISABLE_IMPLICIT_TOKEN', None)
    else:
        os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')


_hf_token_setup()
GEN_DIR = PROJECT / 'dataset'
DATA_ROOT = GEN_DIR / 'generated_5am'
TEXT_ROOT = PROJECT / 'llm_text_dataset'
sys.path.insert(0, str(GEN_DIR))
from scoring import (REWARD_MODES, annotate_chargers, assignment_reward, feasible,  # noqa: E402
                     satisfaction, service_duration)

LOCATIONS = ('apartment', 'company', 'public_area')
DIFFICULTIES = ('easy', 'medium', 'hard')
SPLITS = ('train', 'dev', 'test')
WEEKDAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')


# ------------------------------------------------------------------ data

def load_episodes(split, locations=None, difficulties=None, text_source='llm', max_episodes=None, seed=0):
    """Episodes of one split with each request's natural-language text and oracle actions attached.

    text_source: 'llm' uses llm_text_dataset `text` (LLM text, template where the LLM text failed);
                 'template' uses the generator's template sentence for every request.
    max_episodes: keep a seeded subset, taken round-robin over location x difficulty (learning curves).
    """
    episodes = []
    for loc in locations or LOCATIONS:
        for lev in difficulties or DIFFICULTIES:
            texts = {}
            with open(TEXT_ROOT / loc / lev / f'{split}.jsonl', encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    texts[r['uid']] = r
            with open(DATA_ROOT / loc / lev / f'{split}.jsonl', encoding='utf-8') as f:
                for line in f:
                    ep = json.loads(line)
                    ep['chargers'] = annotate_chargers(ep['chargers'])
                    ep['oracle'] = {m: [] for m in REWARD_MODES}
                    for u in ep['requests']:
                        t = texts[u['uid']]
                        u['nl_text'] = t['text'] if text_source == 'llm' else t['template_text']
                        u['text_source'] = t['text_source'] if text_source == 'llm' else 'template'
                        u['combo'] = t['combo']
                        for m in REWARD_MODES:
                            ep['oracle'][m].append(t[f'oracle_{m}_action'])
                    episodes.append(ep)
    if max_episodes is not None and max_episodes < len(episodes):
        rng = random.Random(seed)
        groups = defaultdict(list)
        for ep in episodes:
            groups[(ep['location'], ep['difficulty'])].append(ep)
        for g in groups.values():
            rng.shuffle(g)
        keys = sorted(groups)
        rng.shuffle(keys)
        picked, k = [], 0
        while len(picked) < max_episodes:
            g = groups[keys[k % len(keys)]]
            if g:
                picked.append(g.pop())
            k += 1
        episodes = picked
    return episodes


# ------------------------------------------------------------------ environment

class ChargingEnv:
    """One operational day, one decision per arriving request: a charger or reject.

    Reward (per decision):
      reject                          0
      charger violating a hard rule   -violation_penalty   (the driver refuses; the charger stays free)
      feasible charger                assignment_reward = base x (1 + lam (2 x satisfaction - 1))
    Busy chargers are always illegal (physical constraint). With symbolic_mask=True, chargers that
    violate the request's hard constraints are illegal as well (symbolic guidance from ground truth).
    """

    def __init__(self, episode, lam=.2, violation_penalty=1., reward_mode='requests', symbolic_mask=False):
        self.ep = episode
        self.users = episode['requests']
        self.chargers = episode['chargers']
        self.meta = episode['metadata']
        self.lam, self.penalty, self.mode, self.symbolic = lam, violation_penalty, reward_mode, symbolic_mask
        self.reset()

    @property
    def num_options(self):
        return len(self.chargers) + 1          # chargers..., reject (last)

    def reset(self):
        self.t = 0
        self.release = [0.] * len(self.chargers)
        self.actions, self.rewards, self.outcomes = [], [], []
        return self

    @property
    def done(self):
        return self.t >= len(self.users)

    @property
    def request(self):
        return self.users[self.t]

    def legal_mask(self):
        u = self.request
        mask = []
        for j, c in enumerate(self.chargers):
            ok = self.release[j] <= u['arrival_h'] + 1e-10
            if ok and self.symbolic:
                ok = feasible(u, c)
            mask.append(ok)
        return mask + [True]

    def step(self, option):
        """option = charger index or num_options-1 (reject). Returns the reward."""
        u = self.request
        if option == len(self.chargers):
            r, outcome, action = 0., 'reject', -1
        else:
            if not self.legal_mask()[option]:
                raise ValueError(f'Illegal option {option} at {u["uid"]}')
            c = self.chargers[option]
            action = int(c['charger_id'])
            if not feasible(u, c):
                r, outcome = -self.penalty, 'violation'
            else:
                r, outcome = assignment_reward(u, c, self.meta, self.mode, self.lam), 'accept'
                self.release[option] = u['arrival_h'] + service_duration(u, c, self.meta['efficiency'])
        self.actions.append(action)
        self.rewards.append(r)
        self.outcomes.append(outcome)
        self.t += 1
        return r

    def summary(self):
        return episode_metrics(self.ep, self.actions, self.lam, self.penalty)


def episode_metrics(ep, actions, lam=.2, violation_penalty=1.):
    """Metrics of a full action list (charger_id or -1 per request), in the llm_text_dataset format.

    reward_<mode> counts feasible assignments only (a violated request is not served), which is the
    definition used for greedy/oracle in episode_metrics.csv; return_per_request adds the penalties.
    """
    by_id = {int(c['charger_id']): c for c in ep['chargers']}
    users, n = ep['requests'], len(ep['requests'])
    served, viol = [], 0
    for u, a in zip(users, actions):
        if a < 0:
            continue
        if feasible(u, by_id[a]):
            served.append((u, by_id[a]))
        else:
            viol += 1
    out = {'acceptance': len(served) / n, 'violation_rate': viol / n,
           'satisfaction': float(np.mean([satisfaction(u, c) for u, c in served])) if served else None}
    for m in REWARD_MODES:
        out[f'reward_{m}'] = sum(assignment_reward(u, c, ep['metadata'], m, lam) for u, c in served) / n
    out['return_per_request'] = out['reward_requests'] - violation_penalty * viol / n
    return out


def oracle_states(ep, mode='requests', **env_kw):
    """Replay the oracle's actions; yields (env before the step, option index of the oracle action)."""
    env = ChargingEnv(ep, **env_kw)
    ids = [int(c['charger_id']) for c in ep['chargers']]
    for a in ep['oracle'][mode]:
        opt = ids.index(a) if a >= 0 else len(ids)
        yield env, opt
        env.step(opt)


# ------------------------------------------------------------------ prompts

INSTRUCTION = ('You are an EV charging assistant. Assign the driver below to one charger, or reject the '
               'request if no suitable charger is free.')


def clock(day_start, hours):
    m = int(round((day_start + hours) * 60)) % (24 * 60)
    return f'{m // 60:02d}:{m % 60:02d}'


def render_state(env, show_service_time=False):
    """Prompt text for the current decision plus the character position that closes each option line.

    Options are the chargers in network order followed by [R] reject. The model's option head reads
    the hidden state at the end of each option line; the value head reads the final position.
    """
    u, ds = env.request, env.meta['day_start_hour']
    lines = [INSTRUCTION,
             f'Time: {clock(ds, u["arrival_h"])} on {WEEKDAYS[env.ep["weekday"]]} (operational day starts 05:00)',
             f'Driver request: "{u["nl_text"]}"',
             'Chargers (distance = from the driver\'s destination):']
    text = '\n'.join(lines) + '\n'
    ends = []
    for j, c in enumerate(env.chargers):
        d = math.hypot(u['dest_x'] - c['x'], u['dest_y'] - c['y'])
        free = env.release[j] <= u['arrival_h'] + 1e-10
        line = (f'[{j}] {"fast" if c["fast"] else "slow"} {c["power_kw"]:g} kW, ${c["price_per_kwh"]:.2f}/kWh, '
                f'{d:.2f} mi, ' + ('free' if free else f'busy until {clock(ds, env.release[j])}'))
        if show_service_time:
            line += f', charging would take {service_duration(u, c, env.meta["efficiency"]):.2f} h'
        text += line
        ends.append(len(text) - 1)
        text += '\n'
    text += '[R] reject'
    ends.append(len(text) - 1)
    text += '\nDecision:'
    return text, ends


def option_letter(j, num_chargers):
    return 'R' if j == num_chargers else str(j)


# ------------------------------------------------------------------ results

def summarize(rows, keys=('location', 'difficulty')):
    """Mean of numeric metrics per group; rows are dicts with the group keys."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        row = dict(zip(keys, g))
        row['episodes'] = len(rs)
        for k in rs[0]:
            if k in keys or isinstance(rs[0][k], str):
                continue
            vals = [r[k] for r in rs if r[k] is not None]
            row[k] = round(float(np.mean(vals)), 6) if vals else None
        out.append(row)
    return out


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
