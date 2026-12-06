#!/usr/bin/env python3
"""Generate *untrained*, reproducible EV charging allocation datasets.

Episodes run from operational 05:00 to next-day 05:00 (configurable).
All difficulty levels use the same *nominal* location/weekday PMF but independently
sample their own episode PMF and arrival timestamps; no shared arrival sequence.
No ML training, LLM API, MILP optimization, or future-information policy.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import logging
import math
import platform
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DIFFICULTIES = ('easy', 'medium', 'hard')
DEFAULT_CONFIG = Path(__file__).with_name('config.json')
CONFIG_PATH_KEYS = ('csv', 'out')
# 'speed' merges charger type and price: every fast charger costs more than every slow one,
# so "prefer cheaper" and "prefer slow" are two wordings of the same preference.
ATTRIBUTES = ('distance', 'speed')
DEFAULT_LOCATION_FAST_RATIO = ('apartment=0.1', 'company=0.1', 'public_area=0.3')
PRESETS = {
    'easy':   {'load': .40, 'hard_prob': .10, 'soft_prob': .35, 'tightness': .15},
    'medium': {'load': .65, 'hard_prob': .25, 'soft_prob': .40, 'tightness': .50},
    'hard':   {'load': .90, 'hard_prob': .40, 'soft_prob': .35, 'tightness': .85},
}


def normalized_key(s):
    s = re.sub(r'<[^>]*>', '', html.unescape((s or '').replace('\ufeff','')))
    return re.sub(r'[^a-z0-9]', '', s.lower())


def location_slug(name):
    """'public area' / 'Public_Area' -> 'public_area'; used for profile keys, paths and IDs."""
    return re.sub(r'[^a-z0-9]+','_',(name or '').strip().lower()).strip('_')


def parse_datetime(value):
    s = html.unescape((value or '').strip()).replace('**','').strip()
    if not s:
        return None
    try:
        # The Baek file should be in a consistent local clock convention.
        dt = datetime.fromisoformat(s.replace('Z','+00:00'))
        if dt.tzinfo is not None:
            # Do not silently strip UTC/time-zone info: that changes local-hour meaning.
            raise ValueError('Timezone-aware timestamp found; normalize CSV to one local timezone first: '+s)
        return dt
    except ValueError as e:
        if 'Timezone-aware' in str(e):
            raise
    # strptime accepts single-digit hours; Baek writes '2022-09-15 2:05', which fromisoformat rejects.
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M',
                '%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M',
                '%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M'):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(master_seed: int, *keys) -> int:
    """Stable across Python versions and permutations of CLI lists (not built-in hash())."""
    txt = json.dumps([master_seed, *keys], separators=(',',':'), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(txt.encode()).digest()[:8], 'little')


def circular_smooth(y, window):
    if window <= 1:
        return y.copy()
    left=window//2
    right=window-left-1
    return np.convolve(np.pad(y, (left,right), mode='wrap'),np.ones(window)/window, mode='valid')


def normalize_probability(x):
    x = np.asarray(x, float)
    if np.any(x < 0) or x.sum() <= 0:
        raise ValueError('Cannot normalize a non-positive arrival histogram')
    return x/x.sum()


class HistoricalProfiles:
    """Construct operational-day (not calendar-day) arrival PMFs.

    Each historical observed operational date contributes a normalized daily PMF
    with equal weight, as in arrival_profile.py's `mode=share`.
    """
    def __init__(self, csv_path, bin_minutes, start_hour, smooth_bins, prior_mass, min_weekday_days,
                 max_skipped_share=.01):
        self.bin_minutes=bin_minutes
        self.start_hour=start_hour
        self.num_bins=1440//bin_minutes
        self.smooth_bins=smooth_bins
        self.prior_mass=prior_mass
        self.min_weekday_days=min_weekday_days
        daily=defaultdict(lambda:np.zeros(self.num_bins,dtype=np.int64))
        self.durations=defaultdict(list)
        self.demands=defaultdict(list)
        self.n_valid=0
        self.n_invalid=0
        with Path(csv_path).open('r',encoding='utf-8-sig',newline='') as f:
            for raw in csv.DictReader(f):
                row={normalized_key(k):v or '' for k,v in raw.items() if k is not None}
                loc=location_slug(row.get('location',''))
                start=parse_datetime(row.get('startdatetime'))
                if start is None:
                    start=parse_datetime(row.get('startday','')+' '+row.get('starttime',''))
                if not loc or start is None:
                    self.n_invalid+=1
                    continue
                shifted=start-timedelta(hours=self.start_hour)
                k=(shifted.hour*60+shifted.minute)//bin_minutes
                daily[(loc,shifted.date())][k]+=1
                self.n_valid+=1
                end=parse_datetime(row.get('enddatetime'))
                if end is None:
                    end=parse_datetime(row.get('endday','')+' '+row.get('endtime',''))
                if end is not None:
                    hours=(end-start).total_seconds()/3600
                    if 0 < hours <= 72:
                        self.durations[loc].append(float(hours))
                try:
                    demand=float(row.get('demand') or 'nan')
                except ValueError:
                    demand=float('nan')
                if demand>0:
                    self.demands[loc].append(demand)
        if self.n_valid==0:
            raise ValueError('Historical CSV has no valid Location + StartDatetime records')
        if self.n_invalid>max_skipped_share*(self.n_valid+self.n_invalid):
            # Silent skipping once dropped every session starting before 10:00; fail loudly instead.
            raise ValueError(f'{self.n_invalid} of {self.n_valid+self.n_invalid} historical rows unparseable '
                             f'(> {max_skipped_share:.0%}); check the Location/StartDatetime format')
        grouped=defaultdict(list)
        pooled=defaultdict(list)
        for (loc,day), counts in daily.items():
            vec=normalize_probability(counts)
            grouped[(loc,day.weekday())].append(vec)
            pooled[loc].append(vec)
        self.nominal={}
        self.source_info={}
        self.locations=sorted(pooled)
        for loc in self.locations:
            for wd in range(7):
                vecs=grouped.get((loc,wd),[])
                is_pooled=len(vecs)<min_weekday_days
                chosen=pooled[loc] if is_pooled else vecs
                p=np.mean(chosen,axis=0)
                p=circular_smooth(p,smooth_bins)
                # Small uniform prior ensures Dirichlet alpha_k>0, also supports zero bins.
                p=normalize_probability(p+prior_mass/self.num_bins)
                self.nominal[(loc,wd)]=p
                self.source_info[(loc,wd)]={
                    'observed_weekday_operational_days':len(vecs),
                    'used_pooled_location_profile':is_pooled,
                    'source_operational_days':len(chosen),
                }

    def profile(self,loc,wd):
        if (loc,wd) not in self.nominal:
            raise ValueError(f'Location {loc!r} not in source. Available: {self.locations}')
        return self.nominal[(loc,wd)].copy(), dict(self.source_info[(loc,wd)])

    def energy_pool(self,loc,args):
        """Historical kWh per session; sessions below --energy-min-kwh are treated as failed plug-ins."""
        return np.asarray([d for d in self.demands.get(loc,[]) if d>=args.energy_min_kwh])

    def sample_energy(self,loc,rng,args):
        raw=(rng.choice(self.energy_pool(loc,args)) if args.energy_source=='historical'
             else rng.uniform(args.energy_min_kwh,args.energy_max_kwh))
        return float(min(raw*args.energy_scale,args.energy_max_kwh))

    def expected_energy(self,loc,args):
        raw=(self.energy_pool(loc,args) if args.energy_source=='historical'
             else np.linspace(args.energy_min_kwh,args.energy_max_kwh,10001))
        return float(np.minimum(raw*args.energy_scale,args.energy_max_kwh).mean())

    def sample_duration(self,loc,rng,args):
        if args.duration_source=='historical' and self.durations.get(loc):
            return float(np.clip(rng.choice(self.durations[loc]),args.min_duration_h,args.max_duration_h))
        return float(rng.uniform(args.min_duration_h,args.max_duration_h))


def sample_day_pmf(base, std, rng):
    """q_day ~ Dirichlet(kappa * q_base), kappa=std^-2 - 1.

    Var[q_day[k]] = std**2 * q_base[k]*(1-q_base[k]). This is
    *between-episode PMF uncertainty*, separate from the requests_per_day iid draws from q_day.
    std=0 -> deterministic PMF; higher std means more day-to-day volatility.
    """
    if std==0:
        return base.copy()
    kappa=1/(std*std)-1
    return rng.dirichlet(kappa*base)


def expected_reference_hours(history,loc,args,ref_kw):
    """Analytic E[reference hours per request]; no RNG, so it never shifts random streams."""
    durations=history.durations.get(loc)
    if args.duration_source=='historical' and durations:
        e_time=float(np.clip(durations,args.min_duration_h,args.max_duration_h).mean())
    else:
        e_time=(args.min_duration_h+args.max_duration_h)/2
    inv_kw=np.mean([1/min(ref_kw,v) for v in args.vehicle_powers_kw])
    e_energy=history.expected_energy(loc,args)*inv_kw/args.efficiency
    return args.time_request_prob*e_time+(1-args.time_request_prob)*e_energy


def requests_for_level(history,loc,args,cfg,ref_kw):
    """Fixed --requests-per-day, else size demand so expected reference load = cfg['load']."""
    if args.requests_per_day is not None:
        return args.requests_per_day
    return max(1,round(cfg['load']*24*args.charger_count/expected_reference_hours(history,loc,args,ref_kw)))


def location_fast_ratios(args):
    """Parse --location-fast-ratio loc=value pairs into {slug: ratio}."""
    out={}
    for item in args.location_fast_ratio:
        loc,_,value=item.partition('=')
        out[location_slug(loc)]=float(value)
    return out


def fast_ratio_for(args,loc):
    return location_fast_ratios(args).get(loc,args.fast_ratio)


def generate_network(rng, args, fast_ratio):
    """One fixed charger network per location, shared by every week, weekday and difficulty."""
    M=args.charger_count
    n_fast=int(np.clip(round(M*fast_ratio),1,M-1))
    sites_n=args.stations if args.stations is not None else min(4,max(2,math.ceil(M/4)))
    sites_n=min(M,sites_n)
    sites=rng.uniform(0,args.map_size_mi,size=(sites_n,2))
    assignment=(list(range(sites_n))*math.ceil(M/sites_n))[:M]
    rng.shuffle(assignment)
    flags=np.asarray([1]*n_fast+[0]*(M-n_fast))
    rng.shuffle(flags)
    chargers=[]
    for j in range(M):
        fast=int(flags[j]); sid=int(assignment[j]); xy=sites[sid]
        kw=float(rng.choice(args.fast_powers_kw if fast else args.slow_powers_kw))
        rate=float(np.clip((args.fast_base_price if fast else args.slow_base_price)
                           +rng.normal(0,args.price_std),args.min_price,args.max_price))
        chargers.append({'charger_id':j,'station_id':sid,'x':round(float(xy[0]),6),
                         'y':round(float(xy[1]),6),'fast':fast,'power_kw':kw,
                         'price_per_kwh':round(rate,6)})
    slow_max=max(c['price_per_kwh'] for c in chargers if not c['fast'])
    fast_min=min(c['price_per_kwh'] for c in chargers if c['fast'])
    if slow_max>=fast_min:
        raise ValueError(f'Slow price {slow_max} >= fast price {fast_min}: "cheaper" would no longer '
                         'mean "slow"; lower --price-std or widen the base price gap')
    return chargers,sites


def create_request_text(user):
    if user['request_type']=='time':
        text=f"I need a charger for {user['duration_h']:.2f} hours."
    else:
        text=f"I need {user['energy_kwh']:.2f} kWh of charging."
    m=user['distance_mode']; lim=user['distance_limit']
    if m=='hard': text+=f' The distance must be at most {lim:.2f} miles.'
    if m=='soft': text+=f' I prefer distance below {lim:.2f} miles.'
    if user['speed_mode']=='hard': text+=' I require a fast charger.'
    if user['speed_mode']=='soft':
        if user['speed_target']=='fast': text+=' I prefer a fast charger.'
        elif user['speed_wording']=='price': text+=' I prefer a cheaper charger.'
        else: text+=' I prefer a slow charger.'
    return text


def feasible(u,c):
    dist=math.hypot(u['dest_x']-c['x'],u['dest_y']-c['y'])
    return ((u['distance_mode']!='hard' or dist <= u['distance_limit'])
            and (u['speed_mode']!='hard' or c['fast']==1))


def fast_demand_multiplier(args,network):
    """Fast-preference probability scale: proportional to the network's realized fast share."""
    share=sum(c['fast'] for c in network['chargers'])/len(network['chargers'])
    return args.fast_constraint_multiplier*share/args.fast_demand_base_ratio


def relax_distance_if_infeasible(u,chargers):
    """Guarantee >=1 statically feasible charger by widening a hard distance cap.

    Only distance can cause zero feasibility (the only hard speed rule is 'fast' and every
    network has a fast charger), so widen it to the nearest charger meeting the fast rule, rounded up to 0.1 mi.
    """
    if any(feasible(u,c) for c in chargers):
        return False
    if u['distance_mode']!='hard':
        raise ValueError('Zero-feasible request without a hard distance cap: '+u['text'])
    nearest=min(math.hypot(u['dest_x']-c['x'],u['dest_y']-c['y']) for c in chargers
                if u['speed_mode']!='hard' or c['fast']==1)
    u['distance_limit']=math.ceil(nearest*10)/10
    return True


def nominal_profile(history,args,loc,wd):
    """(historical PMF, temperature-adjusted nominal PMF, source info) for one location/weekday."""
    q_empirical,profile_info=history.profile(loc,wd)
    logq=np.log(q_empirical)/args.arrival_temperature
    q=normalize_probability(np.exp(logq-logq.max()) + np.finfo(float).tiny)
    return q_empirical,q,profile_info


SPLITS=('train','dev','test')


def assign_splits(args):
    """Episode-level split keyed by (week, weekday) only.

    The same (week, weekday) lands in the same split for every location and difficulty, so test
    sets are comparable across levels. Weeks are shuffled within each weekday and taken rank by
    rank, which keeps every weekday represented in proportion in train, dev and test.
    """
    rank={}
    for wd in args.weekdays:
        order=np.random.default_rng(stable_seed(args.seed,'split',wd)).permutation(args.weeks)
        for r,w in enumerate(order):rank[(int(w)+1,wd)]=r
    tie=np.random.default_rng(stable_seed(args.seed,'split','weekday-order'))
    wd_order={r:{wd:i for i,wd in enumerate(tie.permutation(args.weekdays))} for r in range(args.weeks)}
    episodes=sorted(rank,key=lambda k:(rank[k],wd_order[rank[k]][k[1]]))
    n=len(episodes);n_test=round(args.split_ratios[2]*n);n_dev=round(args.split_ratios[1]*n)
    return {k:('test' if i<n_test else 'dev' if i<n_test+n_dev else 'train') for i,k in enumerate(episodes)}


def episode_uid(loc,level,week,wd):
    return f'{loc}-{level}-w{week:03d}-d{wd}'


def generate_scenario(history,args,loc,wd,week,level,cfg,network,split):
    # INDEPENDENT seeds for every difficulty, including PMFs AND timestamps.
    # Infrastructure is NOT per scenario: the location network is passed in.
    base_key=(loc,wd,week,level)
    seeds={key:stable_seed(args.seed,*base_key,key) for key in
           ('arrival_profile','arrivals','service','constraints')}
    rngs={key:np.random.default_rng(value) for key,value in seeds.items()}
    n_requests=requests_for_level(history,loc,args,cfg,network['reference_kw'])
    q_empirical,q,profile_info=nominal_profile(history,args,loc,wd)
    q_day=sample_day_pmf(q,args.arrival_std,rngs['arrival_profile'])
    bins=rngs['arrivals'].choice(history.num_bins,size=n_requests,p=q_day)
    offsets=(bins+rngs['arrivals'].random(n_requests))*(args.bin_minutes/60.)
    service_rng=rngs['service']
    base=[]
    for offset in offsets:
        kind='time' if service_rng.random()<args.time_request_prob else 'energy'
        dur=history.sample_duration(loc,service_rng,args) if kind=='time' else 0.
        e=history.sample_energy(loc,service_rng,args) if kind=='energy' else 0.
        vmax=float(service_rng.choice(args.vehicle_powers_kw))
        base.append((float(offset),kind,dur,e,vmax))
    base.sort(key=lambda t:t[0])
    chargers,sites=network['chargers'],network['sites']
    user_rng=rngs['service']; cons_rng=rngs['constraints']
    fast_multiplier=fast_demand_multiplier(args,network)
    users=[]
    for rid,(arrival,kind,dur,e,vmax) in enumerate(base):
        anchor=int(user_rng.integers(len(sites)))
        xy=np.clip(sites[anchor]+user_rng.normal(0,args.destination_std_mi,2),0,args.map_size_mi)
        u={'request_id':rid,'arrival_h':round(arrival,8),
           'arrival_clock_minute':round((args.day_start_hour*60+arrival*60)%1440,5),
           'request_type':kind,'duration_h':round(dur,6),
           'energy_kwh':round(e,6),'vehicle_max_kw':vmax,
           'dest_x':round(float(xy[0]),6),'dest_y':round(float(xy[1]),6)}
        r=cons_rng.random()
        u['distance_mode']='hard' if r<cfg['hard_prob'] else ('soft' if r<cfg['hard_prob']+cfg['soft_prob'] else 'none')
        u['distance_weight']=round(float(cons_rng.uniform(args.weight_min,args.weight_max)),6)
        # Speed: hard fast / soft fast / soft slow / none. Only "fast" can be hard.
        hard_fast=min(1.,cfg['hard_prob']*fast_multiplier)
        soft_fast=min(1.-hard_fast,cfg['soft_prob']*fast_multiplier)
        soft_slow=min(1.-hard_fast-soft_fast,cfg['soft_prob']*args.slow_preference_multiplier)
        r=cons_rng.random()
        u['speed_mode'],u['speed_target']=(('hard','fast') if r<hard_fast else
                                           ('soft','fast') if r<hard_fast+soft_fast else
                                           ('soft','slow') if r<hard_fast+soft_fast+soft_slow else ('none',''))
        u['speed_weight']=round(float(cons_rng.uniform(args.weight_min,args.weight_max)),6)
        price_wording=cons_rng.random()<args.cheap_wording_prob
        u['speed_wording']=('' if not u['speed_target'] else
                            'price' if u['speed_target']=='slow' and price_wording else 'speed')
        t=float(np.clip(cfg['tightness']+cons_rng.normal(0,args.tightness_std),0,1))
        mode=u['distance_mode']
        # Interpolate from the loose bound (t=0) to the strict bound (t=1).
        strict,loose=((getattr(args,f'distance_{mode}_strict'),getattr(args,f'distance_{mode}_loose'))
                      if mode!='none' else (0.,0.))
        u['distance_limit']=round(float(loose+(strict-loose)*t),6)
        u['distance_limit_relaxed']=(relax_distance_if_infeasible(u,chargers)
                                     if args.ensure_feasible else False)
        u['text']=create_request_text(u)
        users.append(u)
    meta={
        'location':loc,'weekday':wd,'week':week,'difficulty':level,
        'uid':episode_uid(loc,level,week,wd),'split':split,
        'master_seed':args.seed,'rng_stream_seeds':seeds,
        'requests_per_day':n_requests,
        'requests_per_day_source':'fixed --requests-per-day' if args.requests_per_day is not None
                                  else 'load * 24 * charger_count / expected_reference_hours',
        'expected_reference_hours_per_request':expected_reference_hours(history,loc,args,network['reference_kw']),
        'day_start_hour':args.day_start_hour,
        'episode_hours':24,'bin_minutes':args.bin_minutes,'arrival_std':args.arrival_std,
        'arrival_temperature':args.arrival_temperature,
        'arrival_std_definition':'sd(q_episode[k]) = arrival_std * sqrt(q_base[k]*(1-q_base[k]))',
        'nominal_profile_source':profile_info,'base_and_daily_pmf_shared_across_difficulties':False,
        'nominal_pmf_shared_across_difficulties':True,
        'arrival_times_shared_across_difficulties':False,
        'reference_kw':network['reference_kw'],'efficiency':args.efficiency,
        'actual_fast_ratio':sum(c['fast'] for c in chargers)/len(chargers),
        'charger_count':len(chargers),'target_fast_ratio':fast_ratio_for(args,loc),
        'network_seed':network['seed'],'fast_demand_multiplier':fast_multiplier,
        'ensure_feasible':args.ensure_feasible,
        'distance_relaxed_requests':sum(u['distance_limit_relaxed'] for u in users),'network_shared_across_scenarios_of_location':True,
        'configuration':dict(cfg),
        'arrival_source':'Recorded StartDatetime as arrival proxy; operational day shifted',
        'end_behavior':'Independent episodes; no arrivals after 24h; accepted sessions may finish later',
        'language_labels':'template only; no LLM API calls',
    }
    return users,chargers,q_empirical,q,q_day,meta


def episode_record(scenario):
    """One self-contained JSON line per episode; requests get uids '<episode uid>-rNNN'."""
    users,chargers,_,_,day,meta=scenario
    requests=[{'uid':f"{meta['uid']}-r{u['request_id']:03d}",**u} for u in users]
    return {'uid':meta['uid'],'location':meta['location'],'difficulty':meta['difficulty'],
            'week':meta['week'],'weekday':meta['weekday'],'split':meta['split'],
            'num_requests':len(requests),'num_chargers':len(chargers),
            'metadata':meta,'episode_arrival_pmf':[float(x) for x in day],
            'chargers':chargers,'requests':requests}


PROMPT_VERSION='v4'
PROMPT_FIELDS=('request_type','duration_h','energy_kwh','distance_mode','distance_limit',
               'speed_mode','speed_target','speed_wording')
REWRITE_INSTRUCTIONS=(
    'You turn a structured EV charging request into what the driver would say to a charging assistant.\n'
    'Rules:\n'
    '- Write 1 to 3 natural first-person English sentences in the requested style. Mention the items in any '
    'order and vary sentence structure and word choice; never copy field labels such as "HARD", "SOFT" or '
    '"Energy needed".\n'
    '- Mention every item of the request and nothing else: no deadlines, arrival or departure times, '
    'battery levels, car models, places or extra preferences.\n'
    '- Write numbers as digits, exactly as given and in the given unit (kWh, miles, hours, minutes).\n'
    '- HARD items are strict requirements: the driver refuses any charger that violates them '
    '(e.g. "must", "no more than", "only", "I need").\n'
    '- SOFT items are preferences: the driver still accepts a charger that misses them '
    '(e.g. "I\'d prefer", "ideally", "if possible"). Never phrase a SOFT item as a requirement or a HARD item as a wish.\n'
    '- In every style, each HARD item must be unmistakably non-negotiable ("it has to be a fast charger", '
    '"no more than X miles, anything farther won\'t work"). Merely naming it ("find me a fast charger") '
    'or politely wishing for it ("I\'d appreciate", "ideally") is NOT enough.\n'
    '- Distance means how far the charger is from the driver\'s destination.\n'
    '- Output only the driver\'s words.')


REWRITE_STYLES=('short and direct','casual and friendly','polite',
                'a question to the assistant (e.g. "Can you find me ...?")')


def prompt_input_text(u):
    """Only the fields that carry meaning for this request, with units and HARD/SOFT spelled out.

    Style and duration wording are fixed per request uid (reproducible) so the rewrites vary.
    """
    pick=stable_seed(0,u['uid'],'rewrite_style')
    if u['request_type']=='time':
        minutes=round(u['duration_h']*60);h,m=divmod(minutes,60)
        hm=(f'{h} hours {m} minutes' if h and m else (f'{h} hours' if h else f'{m} minutes')).replace('1 hours','1 hour')
        lines=['Charging duration: '+(hm if (pick>>8)%2 else f"{u['duration_h']:.2f} hours")]
    else:
        lines=[f"Energy needed: {u['energy_kwh']:.2f} kWh"]
    lim=f"{u['distance_limit']:.2f}"
    if u['distance_mode']=='hard':lines.append(f'HARD: the charger must be at most {lim} miles from my destination')
    if u['distance_mode']=='soft':lines.append(f'SOFT: I prefer a charger within {lim} miles of my destination')
    if u['speed_mode']=='hard':lines.append('HARD: it must be a fast charger')
    if u['speed_mode']=='soft':
        if u['speed_target']=='fast':lines.append('SOFT: I prefer a fast charger')
        elif u['speed_wording']=='price':
            lines.append('SOFT: I prefer a cheaper charger (talk about price, not about charging speed)')
        else:lines.append('SOFT: I prefer a slow charger')
    lines.append('Style: '+REWRITE_STYLES[pick%len(REWRITE_STYLES)])
    return '\n'.join('- '+x for x in lines)


def prompt_lines(record):
    """One self-contained rewriting prompt per request (prompts only; nothing is sent to an LLM here)."""
    for u in record['requests']:
        structured={k:u[k] for k in PROMPT_FIELDS}
        input_text=prompt_input_text(u)
        yield {'uid':u['uid'],'episode_uid':record['uid'],'split':record['split'],
               'prompt_version':PROMPT_VERSION,'instructions':REWRITE_INSTRUCTIONS,'input_text':input_text,
               'prompt':REWRITE_INSTRUCTIONS+'\n\nRequest:\n'+input_text,
               'template_text':u['text'],'structured_ground_truth':structured}


def rebuild_prompt_files(out):
    """Rewrite every <loc>/<level>/llm_prompts.jsonl from the existing episode files only.

    Episodes, networks, index and oracle labels are left untouched; the line order matches a fresh run.
    """
    n=0
    for folder in sorted(f for f in Path(out).glob('*/*') if (f/'train.jsonl').is_file()):
        def rows():
            for sp in SPLITS:
                path=folder/f'{sp}.jsonl'
                if path.is_file():
                    with path.open(encoding='utf-8') as f:
                        for line in f:yield from prompt_lines(json.loads(line))
        lines=list(rows());n+=len(lines)
        write_jsonl(folder/'llm_prompts.jsonl',lines)
    return n


def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')


def build_parser():
    p=argparse.ArgumentParser(description='EV synthetic dataset only, 5 AM--5 AM operational days, no training.')
    p.add_argument('--config',default=str(DEFAULT_CONFIG),
                   help='JSON of default arguments (argparse dest names); CLI flags override it')
    p.add_argument('--csv',default=None,help='Baek sessions CSV with Location and StartDatetime')
    p.add_argument('--out',default='generated_5am')
    p.add_argument('--locations',nargs='+',default=['apartment','public_area','company'],
                   help="CSV Location values; spaces may be written as '_' (e.g. public_area)")
    p.add_argument('--weekdays',nargs='+',type=int,default=list(range(7)))
    p.add_argument('--difficulties',nargs='+',choices=DIFFICULTIES,default=list(DIFFICULTIES))
    p.add_argument('--weeks',type=int,default=24,help='Number of distinct simulated weeks')
    p.add_argument('--requests-per-day',type=int,default=None,
                   help='Fixed count for every difficulty; default derives it from --LEVEL-load and --charger-count')
    p.add_argument('--day-start-hour',type=int,default=5,
                   help='0..23, default 05:00: the quietest hour for arrivals in all three locations')
    p.add_argument('--bin-minutes',type=int,default=15)
    p.add_argument('--seed',type=int,default=42,help='Master seed; each scenario+stream gets a hashed sub-seed')
    p.add_argument('--arrival-std',type=float,default=.05,
                   help='0 <= std < 1: per-bin across-day PMF SD = std*sqrt(q*(1-q)); 0=no daily PMF drift')
    p.add_argument('--arrival-temperature',type=float,default=1.,
                   help='1 = historical PMF shape, <1 = sharper peaks, >1 = flatter profile')
    p.add_argument('--profile-smooth-bins',type=int,default=3)
    p.add_argument('--profile-prior-mass',type=float,default=.01,
                   help='Uniform background mass added to averaged 96-bin empirical profile')
    p.add_argument('--min-weekday-days',type=int,default=3,
                   help='If fewer recorded operational days, use location-pooled profile')
    p.add_argument('--split-ratios',nargs=3,type=float,default=[.8,.1,.1],metavar=('TRAIN','DEV','TEST'),
                   help='Episode-level train/dev/test shares, assigned per (week, weekday)')
    p.add_argument('--time-request-prob',type=float,default=.5,
                   help='Share of fixed-duration requests ("charge me for X h"); the rest are energy targets. '
                        'Either way the driver leaves as soon as the charging service ends')
    p.add_argument('--duration-source',choices=('historical','uniform'),default='historical')
    p.add_argument('--min-duration-h',type=float,default=.25)
    p.add_argument('--max-duration-h',type=float,default=12.)
    p.add_argument('--energy-source',choices=('historical','uniform'),default='historical',
                   help='historical = Baek Demand of the location; uniform = U(min, max)')
    p.add_argument('--energy-scale',type=float,default=1.,
                   help='Multiplier on sampled kWh (e.g. 1.25 for larger modern batteries / longer trips)')
    p.add_argument('--energy-min-kwh',type=float,default=1.,
                   help='Historical sessions below this are dropped as failed plug-ins (uniform lower bound)')
    p.add_argument('--energy-max-kwh',type=float,default=100.,help='Cap on scaled kWh')
    p.add_argument('--vehicle-powers-kw',nargs='+',type=float,default=[22,50,75,100,150])
    p.add_argument('--reference-kw',type=float,default=None,
                   help='Charger power for load sizing; default = harmonic mean power of the location network')
    p.add_argument('--efficiency',type=float,default=.92)
    p.add_argument('--charger-count',type=int,default=10,
                   help='Chargers in the fixed per-location network (shared by all difficulties)')
    p.add_argument('--fast-ratio',type=float,default=.35,
                   help='Share of fast chargers for locations not listed in --location-fast-ratio')
    p.add_argument('--location-fast-ratio',nargs='+',default=list(DEFAULT_LOCATION_FAST_RATIO),
                   help='Per-location fast share as loc=value (e.g. apartment=0.1 public_area=0.3)')
    p.add_argument('--stations',type=int,default=None,help='Count of stations, default from M')
    p.add_argument('--map-size-mi',type=float,default=6.)
    p.add_argument('--destination-std-mi',type=float,default=.8)
    p.add_argument('--slow-powers-kw',nargs='+',type=float,default=[10])
    p.add_argument('--fast-powers-kw',nargs='+',type=float,default=[20])
    p.add_argument('--slow-base-price',type=float,default=.25)
    p.add_argument('--fast-base-price',type=float,default=.50)
    p.add_argument('--price-std',type=float,default=0.,
                   help='Per-charger price noise; every slow price must stay below every fast price')
    p.add_argument('--min-price',type=float,default=.10)
    p.add_argument('--max-price',type=float,default=.70)
    p.add_argument('--fast-constraint-multiplier',type=float,default=.6,
                   help='Fast hard/soft probability scale at --fast-demand-base-ratio fast share')
    p.add_argument('--slow-preference-multiplier',type=float,default=.6,
                   help='Scale on --LEVEL-soft-prob for "prefer slow/cheaper" requests')
    p.add_argument('--cheap-wording-prob',type=float,default=.5,
                   help='Share of slow preferences worded as "prefer a cheaper charger"')
    p.add_argument('--fast-demand-base-ratio',type=float,default=.3,
                   help='Network fast share at which fast preferences use the full multiplier; '
                        'other shares scale fast-preference probabilities proportionally')
    p.add_argument('--allow-infeasible',dest='ensure_feasible',action='store_false',
                   help='Keep zero-feasible requests instead of widening their hard distance cap')
    p.add_argument('--tightness-std',type=float,default=.10,
                   help='Variation of per-request threshold tightness, NOT arrival PMF std')
    p.add_argument('--weight-min',type=float,default=.8)
    p.add_argument('--weight-max',type=float,default=1.2)
    p.add_argument('--distance-hard-strict',type=float,default=1.)
    p.add_argument('--distance-hard-loose',type=float,default=3.)
    p.add_argument('--distance-soft-strict',type=float,default=1.5)
    p.add_argument('--distance-soft-loose',type=float,default=2.6)
    p.add_argument('--overwrite',action='store_true',help='Explicitly delete existing OUT directory')
    p.add_argument('--rebuild-prompts',action='store_true',
                   help='Only rewrite llm_prompts.jsonl of an existing OUT from its episode files, then exit')
    for level,vals in PRESETS.items():
        for key,default in vals.items():
            p.add_argument(f'--{level}-{key.replace("_","-")}',type=float,default=default)
    return p


def validate(args,p):
    if args.weeks<1 or (args.requests_per_day is not None and args.requests_per_day<1) or not 0<=args.day_start_hour<=23:
        p.error('weeks and requests must be positive, start hour within 0..23')
    if sorted(set(args.weekdays))!=sorted(args.weekdays) or not set(args.weekdays)<=set(range(7)):
        p.error('weekdays must be unique integers 0..6')
    if len(args.locations)!=len({location_slug(x) for x in args.locations}) or len(args.difficulties)!=len(set(args.difficulties)):
        p.error('locations and difficulties must not contain duplicates')
    if 1440%args.bin_minutes or args.bin_minutes<1 or args.profile_smooth_bins<1:
        p.error('bin-minutes must divide 1440; smooth-bins must >=1')
    if not 0<=args.arrival_std<1 or args.arrival_temperature<=0 or args.profile_prior_mass<=0 or args.min_weekday_days<1:
        p.error('arrival-std must be [0,1), arrival-temperature>0, profile-prior-mass>0, min-weekday-days>=1')
    if min(args.split_ratios)<0 or abs(sum(args.split_ratios)-1)>1e-9:
        p.error('split-ratios must be three non-negative numbers summing to 1')
    if not 0<=args.time_request_prob<=1 or not 0<args.efficiency<=1:
        p.error('invalid time-request-prob or efficiency')
    for lo,hi,name in ((args.min_duration_h,args.max_duration_h,'duration'),
                       (args.energy_min_kwh,args.energy_max_kwh,'energy'),
                       (args.weight_min,args.weight_max,'preference weight'),
                       (args.min_price,args.max_price,'price')):
        if not 0<lo<=hi: p.error(f'invalid {name} min/max')
    for k in ('vehicle_powers_kw','slow_powers_kw','fast_powers_kw'):
        if not getattr(args,k) or min(getattr(args,k))<=0:p.error(k+' must be nonempty and positive')
    if (args.reference_kw is not None and args.reference_kw<=0) or args.charger_count<2 or not 0<args.fast_ratio<1:
        p.error('reference power must be >0; charger-count >=2 (fast/slow mix); 0 < fast-ratio < 1')
    try:
        ratios=location_fast_ratios(args)
    except ValueError:
        p.error('location-fast-ratio entries must look like loc=0.3')
    if any(not 0<r<1 for r in ratios.values()) or any('=' not in x for x in args.location_fast_ratio):
        p.error('location-fast-ratio entries must look like loc=value with 0 < value < 1')
    if args.stations is not None and args.stations<1:p.error('stations must be >=1')
    if args.price_std<0 or args.destination_std_mi<0 or args.tightness_std<0 or args.map_size_mi<=0:
        p.error('stds must be >=0, map size positive')
    if not 0<args.fast_demand_base_ratio<1:
        p.error('fast-demand-base-ratio must be in (0, 1)')
    if not 0<=args.slow_preference_multiplier<=1 or not 0<=args.cheap_wording_prob<=1:
        p.error('slow-preference-multiplier and cheap-wording-prob must be in [0, 1]')
    if not 0<=args.fast_constraint_multiplier<=1:
        p.error('fast-constraint-multiplier must be between 0 and 1')
    for level in DIFFICULTIES:
        cfg=get_level_config(args,level)
        if not (cfg['load']>0 and
                0<=cfg['hard_prob']<=1 and 0<=cfg['soft_prob']<=1 and
                cfg['hard_prob']+cfg['soft_prob']<=1 and 0<=cfg['tightness']<=1):
            p.error(f'bad difficulty preset: {level} {cfg}')
    if args.seed<0:p.error('seed must be >=0')
    if not args.csv:p.error('--csv is required (on the command line or in the config file)')
    if args.energy_scale<=0:p.error('energy-scale must be positive')


def get_level_config(args,level):
    return {key:getattr(args,level+'_'+key) for key in PRESETS[level]}


def apply_config(parser,argv):
    """Load --config (default config.json beside this script) as argparse defaults.

    Relative csv/out paths in the file are resolved against the config file's folder.
    A missing default config is fine; a missing explicitly named one is an error.
    """
    pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--config',default=None)
    named=pre.parse_known_args(argv)[0].config
    path=Path(named or DEFAULT_CONFIG).expanduser().resolve()
    if not path.is_file():
        if named:parser.error(f'Config file not found: {path}')
        return None
    values=json.loads(path.read_text(encoding='utf-8'))
    known={a.dest for a in parser._actions}
    unknown=sorted(set(values)-known)
    if unknown:parser.error(f'Unknown keys in {path}: {unknown}')
    for key in CONFIG_PATH_KEYS:
        if values.get(key) and not Path(values[key]).is_absolute():
            values[key]=str(path.parent/values[key])
    parser.set_defaults(**values)
    return path


def main(argv=None):
    parser=build_parser();config_path=apply_config(parser,argv)
    args=parser.parse_args(argv);validate(args,parser)
    # Prepare destination and explicitly prevent accidental overwrite.
    out=Path(args.out).resolve()
    if args.rebuild_prompts:
        if not (out/'index.csv').is_file():parser.error(f'No generated dataset at {out}')
        print(f'Rewrote {rebuild_prompt_files(out)} prompts ({PROMPT_VERSION}) under {out}')
        return
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:parser.error(f'Output exists and nonempty: {out}; choose a new --out or --overwrite')
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger('dataset');logger.setLevel(logging.INFO);logger.handlers.clear()
    formatter=logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    for handler in (logging.StreamHandler(sys.stdout),logging.FileHandler(out/'run.log',encoding='utf-8')):
        handler.setFormatter(formatter);logger.addHandler(handler)
    file_path=Path(args.csv).expanduser().resolve()
    if not file_path.is_file():raise FileNotFoundError(file_path)
    logger.info('Starting dataset generation: no training, no solver')
    logger.info('CSV: %s',file_path)
    logger.info('Master seed: %s; arrival_std=%s; day start=%02d:00',args.seed,args.arrival_std,args.day_start_hour)
    history=HistoricalProfiles(file_path,args.bin_minutes,args.day_start_hour,
             args.profile_smooth_bins,args.profile_prior_mass,args.min_weekday_days)
    for loc in args.locations:
        if location_slug(loc) not in history.locations:
            raise ValueError(f'Location {loc!r} missing; source has {history.locations}')
        if args.energy_source=='historical' and not len(history.energy_pool(location_slug(loc),args)):
            raise ValueError(f'No Demand >= {args.energy_min_kwh} kWh for {loc!r}; use --energy-source uniform')
    cfg_vars=vars(args).copy()
    cfg_vars['csv']=str(file_path);cfg_vars['out']=str(out)
    run_info={'args':cfg_vars,'config_file':str(config_path) if config_path else None,
              'config_sha256':hash_file(config_path) if config_path else None,'historical_csv_sha256':hash_file(file_path),
              'generator_sha256':hash_file(Path(__file__)),
              'python':platform.python_version(),'numpy':np.__version__,
              'historical_valid_start_rows':history.n_valid,
              'historical_skipped_rows':history.n_invalid,
              'difficulty_presets':{lev:get_level_config(args,lev) for lev in args.difficulties},
              'reproducibility':'Per scenario, per stream stable SHA256-derived seed from master seed, loc, weekday, week, difficulty, stream name',
              'dataset_contents_deterministic':'Generated requests/chargers/pmf/metadata identical when args+input bytes+software unchanged; run.log has timestamps',
              'independent_difficulties':True}
    locations=[location_slug(x) for x in args.locations]
    networks={}
    for loc in locations:
        seed=stable_seed(args.seed,loc,'network')
        chargers,sites=generate_network(np.random.default_rng(seed),args,fast_ratio_for(args,loc))
        # Harmonic mean = average hours per kWh across the network, so sized load matches occupancy.
        ref_kw=args.reference_kw or len(chargers)/sum(1/c['power_kw'] for c in chargers)
        networks[loc]={'seed':seed,'chargers':chargers,'sites':sites,'reference_kw':ref_kw}
        write_json(out/loc/'network.json',{
            'location':loc,'network_seed':seed,'reference_kw':ref_kw,
            'stations':[{'station_id':k,'x':round(float(x),6),'y':round(float(y),6)} for k,(x,y) in enumerate(sites)],
            'chargers':chargers})
        # Location/weekday arrival profiles are shared by every episode, so they are stored once.
        profiles={}
        for wd in args.weekdays:
            hist,nominal,info=nominal_profile(history,args,loc,wd)
            profiles[str(wd)]={'historical':[float(x) for x in hist],'nominal':[float(x) for x in nominal],
                               'source':info}
        write_json(out/loc/'arrival_profiles.json',{'location':loc,'bin_minutes':args.bin_minutes,
                   'day_start_hour':args.day_start_hour,'arrival_temperature':args.arrival_temperature,
                   'weekdays':profiles})
    run_info['networks']={loc:{'network_seed':n['seed'],'charger_count':len(n['chargers']),
                               'fast_chargers':sum(c['fast'] for c in n['chargers']),
                               'target_fast_ratio':fast_ratio_for(args,loc),
                               'fast_demand_multiplier':fast_demand_multiplier(args,n),
                               'stations':len(n['sites']),'reference_kw':n['reference_kw']}
                          for loc,n in networks.items()}
    run_info['requests_per_day']={loc:{lev:requests_for_level(history,loc,args,get_level_config(args,lev),
                                                              networks[loc]['reference_kw'])
                                       for lev in args.difficulties} for loc in locations}
    run_info['expected_energy_kwh_per_request']={loc:history.expected_energy(loc,args) for loc in locations}
    run_info['expected_reference_hours_per_request']={loc:expected_reference_hours(history,loc,args,
                                                                                   networks[loc]['reference_kw'])
                                                      for loc in locations}
    splits=assign_splits(args)
    run_info['split_counts']={sp:sum(v==sp for v in splits.values()) for sp in SPLITS}
    run_info['split_rule']='episode-level; keyed by (week, weekday) so it is identical across locations and levels'
    write_json(out/'run_config.json',run_info)
    idx=[]
    for loc in locations:
        for lev in args.difficulties:
            by_split={sp:[] for sp in SPLITS}
            for week in range(1,args.weeks+1):
                for wd in args.weekdays:
                    rec=episode_record(generate_scenario(history,args,loc,wd,week,lev,get_level_config(args,lev),
                                                         networks[loc],splits[(week,wd)]))
                    by_split[rec['split']].append(rec)
            folder=out/loc/lev
            for sp,recs in by_split.items():
                write_jsonl(folder/f'{sp}.jsonl',recs)
                for line,rec in enumerate(recs):
                    seeds=rec['metadata']['rng_stream_seeds']
                    idx.append({'uid':rec['uid'],'location':loc,'difficulty':lev,'week':rec['week'],
                                'weekday':rec['weekday'],'split':sp,
                                'file':str((folder/f'{sp}.jsonl').relative_to(out)),'line':line,
                                'requests':rec['num_requests'],'chargers':rec['num_chargers'],
                                'master_seed':args.seed,'arrival_profile_seed':seeds['arrival_profile'],
                                'arrival_time_seed':seeds['arrivals']})
            write_jsonl(folder/'llm_prompts.jsonl',(line for sp in SPLITS for rec in by_split[sp]
                                                    for line in prompt_lines(rec)))
        logger.info('Generated %s: %s episodes',loc,sum(r['location']==loc for r in idx))
    write_csv(out/'index.csv',idx,list(idx[0]))
    logger.info('DONE: %d independent daily episodes (%s), %d requests at %s',len(idx),
                ', '.join(f'{sp} {sum(r["split"]==sp for r in idx)}' for sp in SPLITS),
                sum(row['requests'] for row in idx),out)
    logger.info('Next: python milp/solve_dataset.py --root %s  (optimal actions for supervised learning)',out)
    logger.info('Use quality_metrics.py to compute metrics. Never trained a model.')


if __name__=='__main__':
    main()
