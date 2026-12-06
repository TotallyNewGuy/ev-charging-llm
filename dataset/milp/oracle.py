"""Full-information MILP oracle: the best any policy could do knowing every future request.

Binary variable per (request, statically feasible charger); each request is assigned at
most once (rejection is implicit) and two assignments on one charger may not overlap in
time. Same formulation as ev_charging_benchmark.oracle_assignments, solved with scipy's
HiGHS. Not a policy: it is an upper bound used to measure planning headroom.
"""
from __future__ import annotations
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from scoring import assignment_reward, feasible, satisfaction, service_duration


def oracle_diagnostic(users,chargers,meta,mode='requests',lam=.2,time_limit=20.):
    """Return oracle acceptance, reward per request and solver status under reward `mode`."""
    out=solve_oracle(users,chargers,meta,mode,lam,time_limit)
    out.pop('actions');out.pop('objective')
    return out


def solve_oracle(users,chargers,meta,mode='requests',lam=.2,time_limit=20.,release=None):
    """Optimal assignment as actions[i] = charger_id or -1 (reject), aligned with `users`.

    release: optional {charger_id: hour} when a charger becomes free (it is busy before). Used to
    re-solve the rest of a day from an intermediate state: `users` are then the remaining
    requests, and a request arriving before a charger's release time cannot use it. None = all free.
    """
    eta=meta['efficiency']
    n=len(users);options=[];per_user=defaultdict(list);per_charger=defaultdict(list)
    for i,u in enumerate(users):
        for c in chargers:
            if feasible(u,c) and (release is None or u['arrival_h']>=release.get(int(c['charger_id']),0.)-1e-10):
                v=len(options);s=satisfaction(u,c)
                options.append((i,int(c['charger_id']),u['arrival_h'],
                                u['arrival_h']+service_duration(u,c,eta),
                                assignment_reward(u,c,meta,mode,lam),s))
                per_user[i].append(v);per_charger[int(c['charger_id'])].append(v)
    if not options:
        return {'oracle_acceptance_rate':0.,'oracle_reward_per_request':0.,'oracle_accepted_satisfaction':None,
                'oracle_status':'optimal','oracle_upper_bound_per_request':0.,'objective':0.,'actions':[-1]*n}
    overlaps=[]
    for opts in per_charger.values():
        opts=sorted(opts,key=lambda v:options[v][2])
        for k,v in enumerate(opts):
            for w in opts[k+1:]:
                if options[w][2]>=options[v][3]-1e-10:break
                overlaps.append((v,w))
    A=lil_matrix((n+len(overlaps),len(options)))
    for i,opts in per_user.items():
        for v in opts:A[i,v]=1.
    for row,(v,w) in enumerate(overlaps,start=n):A[row,v]=1.;A[row,w]=1.
    res=milp(c=-np.array([o[4] for o in options]),integrality=np.ones(len(options)),bounds=Bounds(0,1),
             constraints=LinearConstraint(A.tocsr(),-np.inf,1.),
             options={'time_limit':float(time_limit),'mip_rel_gap':1e-6})
    # HiGHS dual bound: the true optimum is at most this, even when the time limit stops the search.
    bound=-getattr(res,'mip_dual_bound',np.nan)/n if getattr(res,'mip_dual_bound',None) is not None else None
    if res.x is None:return {'oracle_acceptance_rate':None,'oracle_reward_per_request':None,
                             'oracle_accepted_satisfaction':None,'oracle_status':'failed',
                             'oracle_upper_bound_per_request':bound,'objective':None,'actions':None}
    chosen=[options[v] for v,x in enumerate(res.x) if x>.5]
    actions=[-1]*n
    for i,j,*_ in chosen:actions[i]=j
    return {'actions':actions,'objective':sum(o[4] for o in chosen),
            'oracle_acceptance_rate':len(chosen)/n,
            'oracle_reward_per_request':sum(o[4] for o in chosen)/n,
            'oracle_accepted_satisfaction':float(np.mean([o[5] for o in chosen])) if chosen else None,
            'oracle_status':'optimal' if res.status==0 else 'time_limit_feasible',
            'oracle_upper_bound_per_request':bound}
