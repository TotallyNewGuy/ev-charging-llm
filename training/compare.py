#!/usr/bin/env python3
"""One comparison table across result folders written by evaluate.py / fewshot.py.

  python compare.py results/*                 # overall (ALL) row of every method x training scope
  python compare.py results/* --by-group      # every location x difficulty

A result folder is either flat (results/greedy/summary.csv) or holds one subfolder per training scope
(results/sft_lora/apartment_easy/, ..., results/sft_lora/mixed/). Every row is recomputed from the
episodes.csv files, so the ALL row of per-group models pools the test episodes of all their groups,
with greedy and oracle on exactly the same episodes.

trained_on: "per-group" = one model per location x difficulty; "mixed" = one model on all groups;
"-" = no training scope (baselines, flat legacy folders).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rollout import compare_table

COLS = ('acceptance', 'violation_rate', 'reward_requests', 'share_of_oracle', 'return_per_request',
        'greedy_reward_requests', 'oracle_reward_requests', 'oracle_agreement',
        'violation_rate_llm_text', 'violation_rate_template_text')
INT_FIELDS = ('llm_requests', 'llm_violations', 'llm_accepts', 'template_requests', 'template_violations',
              'template_accepts')
FLOAT_FIELDS = ('acceptance', 'violation_rate', 'reward_requests', 'return_per_request', 'oracle_agreement')


def read_episodes(folder):
    rows = []
    with open(folder / 'episodes.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for k in INT_FIELDS:
                r[k] = int(float(r[k]))
            for k in FLOAT_FIELDS:
                r[k] = float(r[k])
            rows.append(r)
    return rows


def collect(folders):
    """{(method, trained_on, split): [episode rows]}"""
    runs = {}
    for d in map(Path, folders):
        if not d.is_dir():
            continue
        parts = [(d, '-')] if (d / 'episodes.csv').is_file() else \
            [(s, 'mixed' if s.name == 'mixed' else 'per-group') for s in sorted(d.iterdir())
             if (s / 'episodes.csv').is_file()]
        for sub, trained_on in parts:
            meta = json.loads((sub / 'meta.json').read_text()) if (sub / 'meta.json').is_file() else {}
            runs.setdefault((d.name, trained_on, meta.get('split', '')), []).extend(read_episodes(sub))
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+')
    p.add_argument('--by-group', action='store_true')
    p.add_argument('--out', help='also write the table as CSV')
    a = p.parse_args(argv)
    rows = []
    for (method, trained_on, split), eps in collect(a.folders).items():
        dup = len(eps) - len({e['episode_uid'] for e in eps})
        if dup:
            print(f'warning: {method} ({trained_on}) has {dup} episodes in more than one scope')
        for r in compare_table(eps):
            if a.by_group == (r['location'] == 'ALL'):
                continue
            rows.append({'method': method, 'trained_on': trained_on, 'split': split, 'location': r['location'],
                         'difficulty': r['difficulty'], 'episodes': r['episodes'],
                         **{c: '' if r.get(c) is None else r[c] for c in COLS}})
    if not rows:
        raise SystemExit('No episodes.csv found')
    rows.sort(key=lambda r: (r['location'], r['difficulty'], r['method'], r['trained_on']) if a.by_group
              else (r['method'], r['trained_on']))
    cols = list(rows[0])
    width = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print('  '.join(c.ljust(width[c]) for c in cols))
    for r in rows:
        print('  '.join(str(r[c]).ljust(width[c]) for c in cols))
    if a.out:
        with open(a.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
