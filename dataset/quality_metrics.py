#!/usr/bin/env python3
"""Training-free dataset QA. Optional greedy is a hand-written rule (no training); optional
oracle is the full-information MILP upper bound in milp/oracle.py."""
from __future__ import annotations
import argparse
import json
import logging
import sys
from collections import defaultdict,Counter
from pathlib import Path

import numpy as np
from generate_dataset import write_csv, write_json, hash_file
from scoring import (REWARD_MODES, annotate_chargers, assignment_reward, feasible, parts,
                     reference_duration, satisfaction, service_duration)
from milp import oracle_diagnostic


SPLITS=('train','dev','test')


def iter_episodes(root):
    """Yield every episode record of a dataset: <root>/<location>/<difficulty>/<split>.jsonl."""
    for path in sorted(Path(root).glob('*/*/*.jsonl')):
        if path.stem not in SPLITS:continue
        with path.open(encoding='utf-8') as f:
            for line in f:
                yield json.loads(line)


def load_profiles(root,loc,_cache={}):
    key=(str(Path(root).resolve()),loc)
    if key not in _cache:
        _cache[key]=json.loads((Path(root)/loc/'arrival_profiles.json').read_text(encoding='utf-8'))
    return _cache[key]


def load_episode(root,record):
    """(requests, chargers, metadata, nominal PMF, episode PMF) for one episode record."""
    nominal=np.array(load_profiles(root,record['location'])['weekdays'][str(record['weekday'])]['nominal'])
    chargers=annotate_chargers([dict(c) for c in record['chargers']])
    return record['requests'],chargers,record['metadata'],nominal,np.array(record['episode_arrival_pmf'])


def greedy_actions(users,chargers,meta):
    """Online myopic rule: at arrival, the idle feasible charger with the highest satisfaction.

    Returns (actions, reasons) aligned with `users`: actions[i] = charger_id or -1, reasons[i] =
    None, 'static' (no feasible charger) or 'busy' (all feasible chargers occupied).
    """
    eta=meta['efficiency']
    release={int(c['charger_id']):0. for c in chargers}
    actions=[-1]*len(users);reasons=[None]*len(users)
    for i in sorted(range(len(users)),key=lambda k:(users[k]['arrival_h'],users[k]['request_id'])):
        u=users[i]
        suitable=[c for c in chargers if feasible(u,c)]
        if not suitable:reasons[i]='static';continue
        idle=[c for c in suitable if release[int(c['charger_id'])]<=u['arrival_h']+1e-10]
        if not idle:reasons[i]='busy';continue
        choice=max(idle,key=lambda c:(satisfaction(u,c),-c['charger_id']))
        release[int(choice['charger_id'])]=u['arrival_h']+service_duration(u,choice,eta)
        actions[i]=int(choice['charger_id'])
    return actions,reasons


def greedy_diagnostic(users,chargers,meta,modes=REWARD_MODES,lam=.2):
    """The rule never looks at the reward, so one run is scored under every reward mode."""
    actions,reasons=greedy_actions(users,chargers,meta)
    by_id={int(c['charger_id']):c for c in chargers}
    n=len(users);reject=Counter(r for r in reasons if r)
    pairs=[(u,by_id[a]) for u,a in zip(users,actions) if a>=0]
    sats=[satisfaction(u,c) for u,c in pairs]
    out={'greedy_acceptance_rate':len(pairs)/n,
         'greedy_structural_rejections':reject['static'],
         'greedy_busy_rejections':reject['busy'],
         'greedy_accepted_satisfaction':float(np.mean(sats)) if sats else None}
    for mode in modes:
        out[f'greedy_reward_per_request_{mode}']=sum(assignment_reward(u,c,meta,mode,lam) for u,c in pairs)/n
    return out


def calc_metrics(users,chargers,meta,nominal,episode,include_greedy=False,include_oracle=False,
                 reward_modes=REWARD_MODES,satisfaction_weight=.2,oracle_time_limit=120.):
    if not users or not chargers:raise ValueError('Empty users/chargers')
    annotate_chargers(chargers)
    n=len(users);M=len(chargers)
    ref=np.array([reference_duration(u,meta) for u in users],float)
    arrivals=np.array([u['arrival_h'] for u in users],float)
    fs=[{int(c['charger_id']) for c in chargers if feasible(u,c)} for u in users]
    ks=np.array([len(s) for s in fs])
    ev=[]
    for a,d in zip(arrivals,ref):
        ev.append((a,1,1));ev.append((a+d,0,-1))
    current=peak=0
    for _,_,diff in sorted(ev):current+=diff;peak=max(peak,current)
    jacc=[]
    for i in range(n):
        for j in range(i+1,n):
            if max(arrivals[i],arrivals[j])<min(arrivals[i]+ref[i],arrivals[j]+ref[j]):
                union=fs[i]|fs[j]
                if union:jacc.append(len(fs[i]&fs[j])/len(union))
    fast_devices=sum(c['fast']>.5 for c in chargers)
    fast_only=[u for u in users if u['speed_mode']=='hard']
    min_fast_power=min((c['power_kw'] for c in chargers if c['fast']>.5),default=50.)
    fast_hours=sum(u['duration_h'] if u['request_type']=='time' else
                   u['energy_kwh']/(meta['efficiency']*min(u['vehicle_max_kw'],min_fast_power)) for u in fast_only)
    conflicts=[]
    for u,F in zip(users,fs):
        allowed=[c for c in chargers if int(c['charger_id']) in F]
        if len(allowed)<2:continue
        ps=[parts(u,c) for c in allowed]
        keys=[k for k in ('distance','speed') if u[k+'_mode']=='soft']
        active=[k for k in keys if max(p[k] for p in ps)-min(p[k] for p in ps)>1e-9]
        if len(active)<2:continue
        maxima={k:max(p[k] for p in ps) for k in active}
        conflicts.append(not any(all(abs(p[k]-maxima[k])<1e-9 for k in active) for p in ps))
    pp=np.array([c['price_per_kwh'] for c in chargers]);pw=np.array([c['power_kw'] for c in chargers])
    cor=float(np.corrcoef(pp,pw)[0,1]) if M>=3 and pp.std()>0 and pw.std()>0 else None
    hist=np.bincount(np.minimum(np.floor(arrivals*60/meta['bin_minutes']).astype(int),len(nominal)-1),
                     minlength=len(nominal)).astype(float)/n
    # Total variation (1/2 L1) is bounded between 0 and 1.
    q_tv=.5*np.abs(episode-nominal).sum()
    realized_tv=.5*np.abs(hist-nominal).sum()
    r={k:meta[k] for k in ('uid','location','weekday','week','difficulty','split',
                           'requests_per_day','charger_count','day_start_hour','arrival_std','master_seed')}
    r.update({
        'target_load':meta['configuration']['load'],
        'target_fast_ratio':meta['target_fast_ratio'],
        'target_hard_probability':meta['configuration']['hard_prob'],
        'target_soft_probability':meta['configuration']['soft_prob'],
        'target_tightness':meta['configuration']['tightness'],
        'reference_load':float(ref.sum()/(24*M)),
        'reference_peak_load':float(peak/M),
        'fast_only_load':float(fast_hours/(fast_devices*24)) if fast_devices else None,
        'fast_chargers':int(fast_devices),'fast_ratio_realized':fast_devices/M,
        'mean_feasible_count':float(ks.mean()),
        'mean_feasible_ratio':float(ks.mean()/M),
        'zero_feasible_rate':float(np.mean(ks==0)),
        'distance_relaxed_rate':float(np.mean([u.get('distance_limit_relaxed') in (True,'True') for u in users])),
        'single_feasible_rate':float(np.mean(ks==1)),
        'multi_feasible_rate':float(np.mean(ks>=2)),
        'temporal_feasible_overlap':float(np.mean(jacc)) if jacc else None,
        'overlapping_feasible_pairs':len(jacc),
        'preference_conflict_rate':float(np.mean(conflicts)) if conflicts else None,
        'preference_conflict_eligible_requests':len(conflicts),
        'price_power_correlation':cor,
        'time_based_share':sum(u['request_type']=='time' for u in users)/n,
        'mean_reference_hours':float(ref.mean()),
        'reference_crosses_end_rate':float(np.mean(arrivals+ref>24)),
        'reference_active_at_end':int(np.sum((arrivals<=24)&(arrivals+ref>24))),
        'nominal_to_episode_pmf_TV':float(q_tv),
        'nominal_to_sampled_arrivals_TV':float(realized_tv),
        'episode_to_sampled_arrivals_TV':float(.5*np.abs(hist-episode).sum()),
        'observed_arrival_entropy':float(-(hist[hist>0]*np.log(hist[hist>0])).sum()),
        'nominal_arrival_entropy':float(-(nominal[nominal>0]*np.log(nominal[nominal>0])).sum()),
    })
    for k in ('distance','speed'):
        for mode in ('hard','soft','none'):
            r[f'{k}_{mode}_rate']=float(sum(u[k+'_mode']==mode for u in users)/n)
    for target in ('fast','slow'):
        r[f'speed_soft_{target}_rate']=float(sum(u['speed_mode']=='soft' and u['speed_target']==target
                                                 for u in users)/n)
    if include_greedy:r.update(greedy_diagnostic(users,chargers,meta,reward_modes,satisfaction_weight))
    if include_oracle:
        for mode in reward_modes:
            o=oracle_diagnostic(users,chargers,meta,mode,satisfaction_weight,oracle_time_limit)
            r.update({f'{k}_{mode}':v for k,v in o.items()})
            if include_greedy and o['oracle_reward_per_request']:
                # Share of the full-information optimum that the myopic rule already reaches.
                r[f'greedy_to_oracle_reward_ratio_{mode}']=(r[f'greedy_reward_per_request_{mode}']
                                                            /o['oracle_reward_per_request'])
    warnings=[]
    if r['zero_feasible_rate']>.05:warnings.append('high static infeasibility (>5%)')
    if r['multi_feasible_rate']<.25:warnings.append('few multiple-choice users (<25%)')
    if r['overlapping_feasible_pairs']==0:warnings.append('no eligible reference-overlap pairs')
    if abs(r['reference_load']-r['target_load'])>.15:warnings.append('reference load far from target')
    if r['reference_crosses_end_rate']>.20:warnings.append('>20% reference services extend beyond daily window')
    r['qa_warnings']='; '.join(warnings)
    return r,ks


def summarize(rows,profile_groups):
    out={'scenarios':len(rows),'by_difficulty':{},'arrival_profile_volatility':{}}
    keys=('reference_load','reference_peak_load','fast_only_load','mean_feasible_ratio',
          'zero_feasible_rate','distance_relaxed_rate','single_feasible_rate','multi_feasible_rate','temporal_feasible_overlap',
          'preference_conflict_rate','reference_crosses_end_rate',
          'nominal_to_episode_pmf_TV','nominal_to_sampled_arrivals_TV',
          'greedy_acceptance_rate','greedy_structural_rejections','greedy_busy_rejections',
          *[f'{k}_{m}' for m in REWARD_MODES for k in ('oracle_acceptance_rate','greedy_to_oracle_reward_ratio')])
    for lev in sorted({r['difficulty'] for r in rows}):
        group=[r for r in rows if r['difficulty']==lev]
        d={'scenarios':len(group),'qa_warnings_count':sum(bool(r['qa_warnings']) for r in group),
           'requests_per_day':sorted({r['requests_per_day'] for r in group})}
        for k in keys:
            # Oracle columns: only proven-optimal solves; a time-limited incumbent can be far from optimal.
            mode=next((m for m in REWARD_MODES
                       if k in (f'oracle_acceptance_rate_{m}',f'greedy_to_oracle_reward_ratio_{m}')),None)
            vals=[float(r[k]) for r in group if r.get(k) is not None and np.isfinite(float(r[k]))
                  and (mode is None or r.get(f'oracle_status_{mode}')=='optimal')]
            d[k]={'mean':float(np.mean(vals)),'std':float(np.std(vals)),
                  'observations':len(vals)} if vals else None
        for m in REWARD_MODES:
            if any(f'oracle_status_{m}' in r for r in group):
                d[f'oracle_nonoptimal_{m}']=sum(r.get(f'oracle_status_{m}')!='optimal' for r in group)
        out['by_difficulty'][lev]=d
    for (loc,wd),v in sorted(profile_groups.items()):
        base=v[0][0]
        q_matrix=np.stack([x[1] for x in v])
        # Bin-wise SD measured across independent episode probability vectors.
        if not all(np.allclose(base,x[0],rtol=1e-12,atol=1e-13) for x in v):
            raise ValueError(f'Inconsistent nominal location-weekday PMFs for {loc}, weekday {wd}')
        std_bins=q_matrix.std(axis=0)
        param_std=next(r['arrival_std'] for r in rows if r['location']==loc and r['weekday']==wd)
        theoretical_rms=float(param_std*np.sqrt(np.mean(base*(1-base))))
        out['arrival_profile_volatility'][f'{loc}_weekday_{wd}']={
            'episode_pmf_count':len(v),
            'mean_per_bin_pmf_std':float(std_bins.mean()),
            'rms_per_bin_pmf_std':float(np.sqrt(np.mean(std_bins**2))),
            'theoretical_rms_per_bin_pmf_std':theoretical_rms,
            'configured_arrival_std':param_std,
            'mean_profile_total_variation_from_nominal':float(np.mean(.5*np.abs(q_matrix-base).sum(axis=1))),
            'ensemble_mean_total_variation_from_nominal':float(.5*np.abs(q_matrix.mean(axis=0)-base).sum()),
        }
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description='Compute pre-training quality metrics only')
    p.add_argument('--root',default='generated_5am')
    p.add_argument('--out',default='quality_report')
    p.add_argument('--satisfaction-weight',type=float,default=.2,
                   help='lambda in reward = base * (1 + lambda*(2*satisfaction-1)); 1 = satisfaction only')
    p.add_argument('--reward',nargs='+',choices=REWARD_MODES,default=list(REWARD_MODES),
                   help='Reward bases to score greedy/oracle under (columns get a _<mode> suffix): '
                        'per request, demand hours, delivered kWh')
    p.add_argument('--oracle-time-limit',type=float,default=120.,
                   help='Seconds per MILP solve; non-optimal solves are excluded from oracle summaries')
    p.add_argument('--with-oracle',action='store_true',
                   help='Full-information MILP upper bound (scipy HiGHS); slow on large scenarios')
    p.add_argument('--with-greedy',action='store_true',help='Optional deterministic rule-based simulation (not training)')
    args=p.parse_args(argv)
    root=Path(args.root).resolve();out=Path(args.out).resolve()
    if not (root/'index.csv').is_file():p.error(f'Missing index.csv at {root}')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'qa_run_config.json', {
        'generated_dataset_root':str(root),
        'source_run_config_sha256':hash_file(root/'run_config.json') if (root/'run_config.json').is_file() else None,
        'qa_script_sha256':hash_file(Path(__file__)),
        'include_greedy':args.with_greedy,'include_oracle':args.with_oracle,'reward_modes':args.reward,
        'satisfaction_weight':args.satisfaction_weight,'oracle_time_limit':args.oracle_time_limit,
        'numpy':np.__version__,
    })
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
         handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(out/'qa.log',encoding='utf-8')])
    rows=[]; counts=[];groups=defaultdict(list)
    for episode in iter_episodes(root):
        users,chargers,meta,nominal,day=load_episode(root,episode)
        record,ks=calc_metrics(users,chargers,meta,nominal,day,args.with_greedy,args.with_oracle,args.reward,
                                 args.satisfaction_weight,args.oracle_time_limit)
        rows.append(record)
        groups[(meta['location'],meta['weekday'])].append((nominal,day))
        for u,k in zip(users,ks):
            counts.append({'uid':u['uid'],'episode_uid':meta['uid'],'difficulty':meta['difficulty'],
                           'feasible_charger_count':int(k)})
    write_csv(out/'scenario_metrics.csv',rows,list(rows[0]))
    write_csv(out/'feasible_counts.csv',counts,list(counts[0]))
    summary=summarize(rows,groups)
    write_json(out/'summary.json',summary)
    logging.info('QA complete: %d episodes, %d requests; no trained model',len(rows),len(counts))
    logging.info('Pre-training quality metrics at %s',out)


if __name__=='__main__':main()
