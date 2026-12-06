#!/usr/bin/env python3
"""Solve the full-information MILP for every episode of a generated dataset.

Writes <root>/<location>/<difficulty>/oracle_<reward>.jsonl next to train/dev/test.jsonl, one line
per episode, keyed by the episode uid. `actions[i]` is the optimal charger_id for the i-th request
of that episode (same order as its `requests`), or -1 for rejection.

The oracle sees every future request of the day, so its actions are hindsight labels: useful for
supervised imitation and pre-training, but not always reproducible by an online policy.

Example:
  python milp/solve_dataset.py --root generated_5am --reward requests --workers 4
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))  # run as a script from any directory

from milp.oracle import solve_oracle
from quality_metrics import SPLITS, load_episode
from scoring import REWARD_MODES


def solve_one(job):
    root,record,mode,lam,time_limit=job
    users,chargers,meta,_,_=load_episode(root,record)
    start=time.perf_counter()
    sol=solve_oracle(users,chargers,meta,mode,lam,time_limit)
    n=len(users)
    return {'uid':record['uid'],'split':record['split'],'location':record['location'],
            'difficulty':record['difficulty'],'week':record['week'],'weekday':record['weekday'],
            'reward_mode':mode,'satisfaction_weight':lam,'status':sol['oracle_status'],
            'objective':sol['objective'],'reward_per_request':sol['oracle_reward_per_request'],
            'upper_bound_per_request':sol['oracle_upper_bound_per_request'],
            'acceptance_rate':sol['oracle_acceptance_rate'],
            'accepted_satisfaction':sol['oracle_accepted_satisfaction'],
            'num_requests':n,'actions':sol['actions'],
            'solve_seconds':round(time.perf_counter()-start,3)}


def episodes_of(folder):
    for split in SPLITS:
        path=folder/f'{split}.jsonl'
        if path.is_file():
            with path.open(encoding='utf-8') as f:
                for line in f:yield json.loads(line)


def main(argv=None):
    p=argparse.ArgumentParser(description='Optimal hindsight actions for every episode (scipy HiGHS MILP)')
    p.add_argument('--root',default='generated_5am')
    p.add_argument('--reward',nargs='+',choices=REWARD_MODES,default=list(REWARD_MODES),
                   help='Reward base(s) to optimize; one oracle_<reward>.jsonl per base')
    p.add_argument('--satisfaction-weight',type=float,default=.2)
    p.add_argument('--time-limit',type=float,default=300.,help='Seconds per episode; non-optimal solves are flagged')
    p.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    p.add_argument('--locations',nargs='+',default=None,help='Subset of location folders')
    p.add_argument('--difficulties',nargs='+',default=None,help='Subset of difficulty folders')
    p.add_argument('--overwrite',action='store_true',help='Re-solve folders whose oracle file is already complete')
    a=p.parse_args(argv)
    root=Path(a.root).resolve()
    if not (root/'index.csv').is_file():p.error(f'Missing index.csv at {root}')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(root/'oracle_solve.log',encoding='utf-8')])
    folders=sorted(f for f in root.glob('*/*') if f.is_dir() and (f/'train.jsonl').is_file()
                   and (a.locations is None or f.parent.name in a.locations)
                   and (a.difficulties is None or f.name in a.difficulties))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for folder in folders:
            records=list(episodes_of(folder))
            for mode in a.reward:
                out=folder/f'oracle_{mode}.jsonl'
                if out.is_file() and not a.overwrite and sum(1 for _ in out.open())==len(records):
                    logging.info('%s: complete, skipped (use --overwrite to re-solve)',out.relative_to(root))
                    continue
                start=time.perf_counter()
                jobs=[(root,r,mode,a.satisfaction_weight,a.time_limit) for r in records]
                rows=list(pool.map(solve_one,jobs))   # map keeps the episode order
                tmp=out.with_suffix('.jsonl.tmp')
                with tmp.open('w',encoding='utf-8') as f:
                    for row in rows:f.write(json.dumps(row,sort_keys=True)+'\n')
                tmp.replace(out)
                status=Counter(r['status'] for r in rows)
                logging.info('%s: %d episodes in %.0fs, status %s',out.relative_to(root),len(rows),
                             time.perf_counter()-start,dict(status))
                if set(status)-{'optimal'}:
                    logging.warning('Non-optimal solves present; raise --time-limit or drop them for training')


if __name__=='__main__':main()
