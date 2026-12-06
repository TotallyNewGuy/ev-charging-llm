#!/usr/bin/env python3
"""Regression tests, fully synthetic inputs, no user data required."""
from __future__ import annotations
import csv
import hashlib
import json
import tempfile
import types
from datetime import datetime,timedelta
from pathlib import Path

import numpy as np
from generate_dataset import (HistoricalProfiles, assign_splits, feasible, sample_day_pmf, stable_seed,
                              main as generate_main)
from milp.oracle import solve_oracle
from quality_metrics import calc_metrics, greedy_diagnostic, iter_episodes, load_episode
from scoring import service_duration


def test_pmf_std():
    rng=np.random.default_rng(808)
    base=np.array([.25,.75])
    for s in (.05,.20):
        arr=np.asarray([sample_day_pmf(base,s,rng)[0] for _ in range(5000)])
        expected=s*np.sqrt(base[0]*(1-base[0]))
        assert abs(arr.std()-expected)<.12*expected,(s,arr.std(),expected)
    assert np.all(sample_day_pmf(base,0,np.random.default_rng(4))==base)
    assert stable_seed(1,'a','easy')==stable_seed(1,'a','easy')
    assert stable_seed(1,'a','easy')!=stable_seed(1,'a','hard')


def create_history(path):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['Location','StartDatetime','EndDatetime','Demand'])
        for k in range(42):
            day=datetime(2025,1,6)+timedelta(days=k)
            for loc,h in [('apartment',19),('company',15),('public area',13)]:
                for i in range(4):
                    start=day+timedelta(hours=h+i)
                    end=start+timedelta(hours=2.5+i*.1)
                    w.writerow([loc,start.isoformat(sep=' '),end.isoformat(sep=' '),12+3*i])
        # Tuesday 02:30 belongs to operational Monday; shift by 9h. Written like Baek: no zero padding.
        w.writerow(['public area','2025-01-07 2:30','2025-01-07 3:30',8])


def test_splits():
    args=types.SimpleNamespace(seed=20261026,weeks=24,weekdays=list(range(7)),split_ratios=[.8,.1,.1])
    split=assign_splits(args)
    assert len(split)==168 and set(split)=={(w,d) for w in range(1,25) for d in range(7)}
    counts={sp:sum(v==sp for v in split.values()) for sp in ('train','dev','test')}
    assert counts=={'train':134,'dev':17,'test':17},counts
    for sp in ('dev','test'):
        days=[d for (w,d),v in split.items() if v==sp]
        assert set(days)==set(range(7)) and max(days.count(d) for d in range(7))<=3, (sp,days)
    assert assign_splits(args)==split, 'deterministic'


def first_episode(root,level):
    return next(e for e in iter_episodes(root) if e['difficulty']==level)


def test_project():
    with tempfile.TemporaryDirectory(prefix='ev_qa_v2_') as scratch:
        root=Path(scratch);csvfile=root/'mock_history.csv';create_history(csvfile)
        # Built-in defaults only: the user's config.json must not change what the tests check.
        empty=root/'empty_config.json';empty.write_text('{}')
        profiles=HistoricalProfiles(csvfile,15,9,1,.01,2)
        assert profiles.n_invalid==0, 'single-digit hours (e.g. "2:30") must parse'
        monday,_=profiles.profile('public_area',0)
        # The extra Tuesday 02:30 start must map to bin 70 (17:30 after Monday 9am).
        assert monday[70]>0.0001,monday[70]
        def generate(out,std,seed,*extra):
            generate_main(['--config',str(empty),'--csv',str(csvfile),'--out',str(out),'--weeks','1',
                           '--locations','public_area','--weekdays','0','--requests-per-day','8',
                           '--arrival-std',str(std),'--seed',str(seed),*extra])
        generate(root/'a',0,77)
        generate(root/'b',0,77)
        loc=Path('public_area')
        files=[loc/'network.json',loc/'arrival_profiles.json',Path('index.csv')]+[
            loc/lev/f for lev in ('easy','medium','hard') for f in ('train.jsonl','dev.jsonl','test.jsonl','llm_prompts.jsonl')]
        for f in files:
            assert hashlib.sha256((root/'a'/f).read_bytes()).digest()==hashlib.sha256((root/'b'/f).read_bytes()).digest(),f
        arrivals=[]
        for lev in ('easy','medium','hard'):
            ep=first_episode(root/'a',lev)
            assert ep['uid']=='public_area-%s-w001-d0'%lev and ep['week']==1 and ep['weekday']==0
            users,c,meta,q,qday=load_episode(root/'a',ep)
            assert np.allclose(q,qday)
            arrivals.append([u['arrival_h'] for u in users])
            assert all(0<=u['arrival_h']<24 for u in users)
            assert len({u['uid'] for u in users})==len(users) and users[0]['uid']==ep['uid']+'-r000'
            assert meta['day_start_hour']==5, 'built-in default operational day starts at 05:00'
            m,counts=calc_metrics(users,c,meta,q,qday)
            assert len(counts)==8
            assert m['nominal_to_episode_pmf_TV']<1e-12
        assert arrivals[0]!=arrivals[1] and arrivals[1]!=arrivals[2] and arrivals[0]!=arrivals[2], \
            'Independent difficulty arrival sequences required'
        generate(root/'c',.25,77)
        ep=first_episode(root/'c','easy')
        users,c,meta,q,qday=load_episode(root/'c',ep)
        assert abs(q.sum()-1)<1e-10 and abs(qday.sum()-1)<1e-10
        assert float(np.abs(q-qday).sum())>.01
        assert meta['arrival_std']==.25
        assert meta['rng_stream_seeds']['arrivals'] != meta['rng_stream_seeds']['arrival_profile']
        # One fixed network per location, identical for every difficulty and week.
        network=json.loads((root/'c'/loc/'network.json').read_text())['chargers']
        assert all(first_episode(root/'c',lev)['chargers']==network for lev in ('easy','medium','hard'))
        assert len(c)==10 and meta['charger_count']==10
        assert sum(x['fast'] for x in c)==3, 'public_area default fast share is 0.3'
        assert 'price_mode' not in users[0], 'price merged into speed preference'
        assert all(u['speed_wording']!='price' or u['speed_target']=='slow' for u in users)
        assert max(x['price_per_kwh'] for x in c if not x['fast'])<min(
            x['price_per_kwh'] for x in c if x['fast']), 'cheaper must mean slow'
        full=calc_metrics(users,c,meta,q,qday,include_greedy=True,include_oracle=True)[0]
        assert full['zero_feasible_rate']==0, 'feasibility guaranteed by default'
        for mode in ('requests','hours','energy'):
            assert full[f'oracle_status_{mode}']=='optimal'
            assert full[f'greedy_to_oracle_reward_ratio_{mode}']<=1+1e-9, 'oracle is an upper bound on greedy'
        # Oracle labels: legal, non-overlapping, and at least as good as greedy.
        sol=solve_oracle(users,c,meta)
        assert len(sol['actions'])==len(users)
        busy={}
        for u,j in zip(users,sol['actions']):
            if j<0:continue
            charger=next(x for x in c if x['charger_id']==j)
            assert feasible(u,charger)
            busy.setdefault(j,[]).append((u['arrival_h'],u['arrival_h']+service_duration(u,charger,meta['efficiency'])))
        for spans in busy.values():
            spans.sort()
            assert all(a[1]<=b[0]+1e-9 for a,b in zip(spans,spans[1:])), 'no overlap on a charger'
        assert sol['objective']/len(users)>=greedy_diagnostic(users,c,meta)['greedy_reward_per_request_requests']-1e-9
        assert all(u['request_type']=='time' or u['energy_kwh'] in (8.,12.,15.,18.,21.) for u in users), \
            'energy targets sampled from historical Demand'
        # Without --requests-per-day the count follows load * charger count.
        def derived(out,count):
            generate_main(['--config',str(empty),'--csv',str(csvfile),'--out',str(out),'--weeks','1',
                           '--locations','public_area',
                           '--weekdays','0','--seed','77','--charger-count',str(count)])
            metas={lev:first_episode(out,lev)['metadata'] for lev in ('easy','medium','hard')}
            for m in metas.values():
                assert m['requests_per_day']==round(m['configuration']['load']*24*count
                                                    /m['expected_reference_hours_per_request']),m
            return {lev:m['requests_per_day'] for lev,m in metas.items()}
        small,big=derived(root/'d',5),derived(root/'e',15)
        assert small['easy']<small['medium']<small['hard'],small
        assert all(big[lev]>2*small[lev] for lev in small),(small,big)
    print('PASS: shifted operational weekday, independent arrivals, PMF std, deterministic seeds, QA, fixed network, '
          'episode splits, oracle labels.')


if __name__=='__main__':
    test_pmf_std()
    test_splits()
    test_project()
