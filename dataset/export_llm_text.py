#!/usr/bin/env python3
"""Export the LLM request texts as a tidy dataset: <out>/<location>/<difficulty>/<split>.jsonl.

One line per request, in episode order (same order as generated_5am/<loc>/<level>/<split>.jsonl and
their oracle actions). `text` is the accepted LLM text, or the template text when the LLM text failed
its checks (`text_source` tells which). Each line also carries the baseline actions (greedy rule and
the MILP oracle for each reward mode); episode_metrics.csv and policy_summary.csv score them with
scoring.py, the same definitions a learned policy should be scored with.
Without an LLM run (no <run>/llm_rewrites.jsonl), every request keeps its template text, so the whole
pipeline also works without an OpenAI key.

  python3 export_llm_text.py --root generated_5am --run llm_runs/full --out ../llm_text_dataset
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from quality_metrics import greedy_actions, load_episode
from scoring import REWARD_MODES, assignment_reward, satisfaction
from llm_rewrite import combo

GT_FIELDS=('request_type','energy_kwh','duration_h','distance_mode','distance_limit',
           'speed_mode','speed_target','speed_wording')
SPLITS=('train','dev','test')
POLICIES=('greedy',)+tuple(f'oracle_{m}' for m in REWARD_MODES)
LAM=.2  # satisfaction weight used by the oracle labels


def score(users,chargers,meta,actions):
    """Acceptance, mean satisfaction of accepted requests and reward per request under every mode."""
    by_id={int(c['charger_id']):c for c in chargers};n=len(users)
    pairs=[(u,by_id[a]) for u,a in zip(users,actions) if a>=0]
    out={'acceptance':len(pairs)/n,
         'satisfaction':float(np.mean([satisfaction(u,c) for u,c in pairs])) if pairs else None}
    for m in REWARD_MODES:out[f'reward_{m}']=sum(assignment_reward(u,c,meta,m,LAM) for u,c in pairs)/n
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',default='generated_5am');p.add_argument('--run',default='llm_runs/full')
    p.add_argument('--out',default='../llm_text_dataset')
    a=p.parse_args(argv)
    root,out=Path(a.root),Path(a.out)
    rewrites={}
    run_file=Path(a.run)/'llm_rewrites.jsonl'
    if run_file.is_file():
        with open(run_file,encoding='utf-8') as f:
            for line in f:
                d=json.loads(line);rewrites[d['uid']]=d
    else:
        print(f'No {run_file}: every request keeps its template text')
    stats=defaultdict(lambda:[0,0]);n_total=0;missing=0;ep_rows=[];worst_gap=0.
    for folder in sorted(f for f in root.glob('*/*') if (f/'train.jsonl').is_file()):
        loc,lev=folder.parent.name,folder.name
        oracle={m:{} for m in REWARD_MODES}
        for m in REWARD_MODES:
            with open(folder/f'oracle_{m}.jsonl',encoding='utf-8') as f:
                for line in f:
                    o=json.loads(line);oracle[m][o['uid']]=o
        for split in SPLITS:
            rows=[]
            with open(folder/f'{split}.jsonl',encoding='utf-8') as f:
                for line in f:
                    ep=json.loads(line)
                    users,chargers,meta,_,_=load_episode(root,ep)
                    acts={'greedy':greedy_actions(users,chargers,meta)}
                    for m in REWARD_MODES:
                        o=oracle[m][ep['uid']]
                        if len(o['actions'])!=len(users):raise ValueError(f"oracle_{m} length mismatch for {ep['uid']}")
                        acts[f'oracle_{m}']=(o['actions'],None)
                    er={'episode_uid':ep['uid'],'location':loc,'difficulty':lev,'split':split,'week':ep['week'],
                        'weekday':ep['weekday'],'num_requests':len(users),
                        'llm_text_share':sum(bool(rewrites.get(u['uid'],{}).get('passed')) for u in users)/len(users)}
                    for pol in POLICIES:
                        for k,v in score(users,chargers,meta,acts[pol][0]).items():er[f'{pol}_{k}']=v
                    for m in REWARD_MODES:
                        o=oracle[m][ep['uid']];er[f'oracle_{m}_status']=o['status']
                        worst_gap=max(worst_gap,abs(er[f'oracle_{m}_reward_{m}']-o['reward_per_request']))
                    ep_rows.append(er)
                    for i,u in enumerate(ep['requests']):
                        d=rewrites.get(u['uid'])
                        if d is None:missing+=1
                        ok=bool(d and d['passed'])
                        rows.append({'uid':u['uid'],'episode_uid':ep['uid'],'location':loc,'difficulty':lev,
                                     'split':split,'week':ep['week'],'weekday':ep['weekday'],'request_index':i,
                                     'text':d['text'] if ok else u['text'],
                                     'text_source':'llm' if ok else 'template',
                                     'llm_text':d['text'] if d else None,'template_text':u['text'],
                                     'llm_passed':ok,
                                     'llm_failures':(d['rule_failures']+d['verify_failures']) if d else ['no_llm_result'],
                                     'combo':d['combo'] if d else combo(u),
                                     **{k:u[k] for k in GT_FIELDS},
                                     'distance_limit_relaxed':u['distance_limit_relaxed'],
                                     'greedy_action':acts['greedy'][0][i],
                                     'greedy_reject_reason':acts['greedy'][1][i],
                                     **{f'oracle_{m}_action':acts[f'oracle_{m}'][0][i] for m in REWARD_MODES}})
                        stats[(loc,lev,split)][0]+=ok;stats[(loc,lev,split)][1]+=1
            dest=out/loc/lev/f'{split}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True)
            with open(dest,'w',encoding='utf-8') as f:
                for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
            n_total+=len(rows)
    with open(out/'summary.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['location','difficulty','split','requests','llm_text','template_fallback','llm_share'])
        for (loc,lev,split),(ok,n) in sorted(stats.items()):w.writerow([loc,lev,split,n,ok,n-ok,f'{ok/n:.4f}'])
    with open(out/'episode_metrics.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(ep_rows[0]));w.writeheader();w.writerows(ep_rows)
    groups=defaultdict(list)
    for r in ep_rows:groups[(r['location'],r['difficulty'],r['split'])].append(r)
    metric_cols=[c for c in ep_rows[0] if c.startswith(POLICIES) and not c.endswith('_status')]
    with open(out/'policy_summary.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['location','difficulty','split','episodes']+[f'mean_{c}' for c in metric_cols])
        for key,rs in sorted(groups.items()):
            w.writerow(list(key)+[len(rs)]+[round(float(np.mean([r[c] for r in rs if r[c] is not None])),6)
                                            for c in metric_cols])
    if worst_gap>1e-6:raise ValueError(f'oracle reward recomputation differs from solver output by {worst_gap}')
    ok=sum(v[0] for v in stats.values())
    print(f'Wrote {n_total} requests to {out} ({ok} LLM text, {n_total-ok} template fallback, {missing} without LLM result)')
    print(f'{len(ep_rows)} episodes scored; oracle rewards match the solver output (max diff {worst_gap:.1e})')


if __name__=='__main__':main()
