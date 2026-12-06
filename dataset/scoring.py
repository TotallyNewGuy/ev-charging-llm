"""Shared problem semantics: feasibility, service time, satisfaction and reward.

Used by quality_metrics.py (QA + greedy baseline) and milp/oracle.py (full-information
upper bound), so every policy is scored under exactly the same definitions.
"""
from __future__ import annotations
import math

import numpy as np
from generate_dataset import feasible  # hard constraints: distance cap, require fast

REWARD_MODES=('requests','hours','energy')


def reference_duration(u,meta):
    """Charger-independent demand hours (energy targets at the network reference power)."""
    if u['request_type']=='time':return u['duration_h']
    return u['energy_kwh']/(meta['efficiency']*min(u['vehicle_max_kw'],meta['reference_kw']))


def service_duration(u,c,eta):
    """Hours charger c is occupied; the driver leaves as soon as the service ends."""
    if u['request_type']=='time':return u['duration_h']
    return u['energy_kwh']/(eta*min(u['vehicle_max_kw'],c['power_kw']))


def delivered_kwh(u,c,eta):
    if u['request_type']=='energy':return u['energy_kwh']
    return u['duration_h']*eta*min(u['vehicle_max_kw'],c['power_kw'])


def annotate_chargers(chargers):
    """Speed-preference scores relative to the network's best option (idempotent).

    prefer fast: power / fastest power (10 kW vs 20 kW -> 0.5);
    prefer slow/cheaper: cheapest price / price (0.50 vs 0.25 USD/kWh -> 0.5).
    """
    top_kw=max(c['power_kw'] for c in chargers);low_price=min(c['price_per_kwh'] for c in chargers)
    for c in chargers:
        c['fast_pref_score']=c['power_kw']/top_kw
        c['cheap_pref_score']=low_price/c['price_per_kwh']
    return chargers


def parts(u,c):
    """Soft-preference scores in [0, 1], proportional to how well charger c meets them."""
    scores={}
    if u['distance_mode']=='soft':
        d=math.hypot(u['dest_x']-c['x'],u['dest_y']-c['y'])
        scores['distance']=float(np.clip(1-d/(2*max(.01,u['distance_limit'])),0,1))
    if u['speed_mode']=='soft':
        scores['speed']=float(c['fast_pref_score'] if u['speed_target']=='fast' else c['cheap_pref_score'])
    return scores


def satisfaction(u,c):
    ps=parts(u,c)
    if not ps:return .5
    return sum(u[k+'_weight']*v for k,v in ps.items())/sum(u[k+'_weight'] for k in ps)


def assignment_reward(u,c,meta,mode='requests',lam=.2):
    """Base value x satisfaction factor. 'hours' uses charger-independent demand hours, so
    parking an energy request on a slow charger is never rewarded for occupying it longer."""
    base={'requests':lambda:1.,'hours':lambda:reference_duration(u,meta),
          'energy':lambda:delivered_kwh(u,c,meta['efficiency'])}[mode]()
    return base*(1+lam*(2*satisfaction(u,c)-1))
