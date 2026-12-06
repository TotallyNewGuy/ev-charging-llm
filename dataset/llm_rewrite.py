#!/usr/bin/env python3
"""Rewrite templated EV charging requests into natural language with an OpenAI model, then verify them.

Two stages per request:
  rewrite  prompt from llm_prompts.jsonl -> the driver's words
  verify   a blind second call parses those words back into structured fields (it never sees the
           ground truth); the parse is compared with structured_ground_truth, together with rule
           checks on numbers, units and keywords.
A text is accepted only if both pass. Failed or missing requests can be re-sent (--retry).

Commands
  pilot     small stratified sample (N per request-structure combo), real-time API, rewrite+verify+report
  prepare   write Batch API input files for one stage (rewrite, or verify of collected rewrites)
  submit    upload prepared files and create batches (state kept in <run>/state.json)
  status    show batch progress
  collect   download finished batches into <run>/<stage>_results.jsonl
  finalize  checks + verification -> <run>/llm_rewrites.jsonl, summary.json, failed_uids.txt

Full run with the Batch API (50% cheaper, results within 24 h):
  python llm_rewrite.py prepare  --run llm_runs/full --stage rewrite --model gpt-6-luna
  python llm_rewrite.py submit   --run llm_runs/full
  python llm_rewrite.py status   --run llm_runs/full        # repeat until all batches are completed
  python llm_rewrite.py collect  --run llm_runs/full
  python llm_rewrite.py prepare  --run llm_runs/full --stage verify
  python llm_rewrite.py submit / status / collect  (same as above)
  python llm_rewrite.py finalize --run llm_runs/full
Nothing in generated_*/ is modified; the run folder holds every input, output and result.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate_dataset import PROMPT_VERSION  # noqa: E402

STAGES=('rewrite','verify')
VERIFY_INSTRUCTIONS=(
    'Extract the EV charging request from the driver\'s message. Reply with one JSON object only:\n'
    '{"request_type": "energy" or "time", "energy_kwh": number or null, '
    '"duration_hours": number or null (convert minutes to hours), '
    '"distance_mode": "none", "hard" or "soft", "distance_limit_miles": number or null, '
    '"speed_mode": "none", "hard" or "soft", "speed_target": "fast", "slow" or null}\n'
    'Definitions: "energy" = the driver asks for an amount of energy; "time" = the driver asks to charge '
    'for a length of time. Distance is between the charger and the driver\'s destination. '
    '"hard" = a strict requirement (the driver would refuse a charger that violates it); '
    '"soft" = a preference (the driver would still accept a charger that misses it); '
    '"none" = not mentioned. Price counts as a speed condition, because the cheaper chargers are the slow ones: '
    'a preference for a cheaper or lower-priced charger is speed_mode "soft" with speed_target "slow". '
    'speed_target is null exactly when speed_mode is "none". Do not guess anything that is not stated.')


# ---------------------------------------------------------------- data

def load_prompts(root,locations=None,difficulties=None,splits=None):
    rows=[]
    paths=sorted(Path(root).glob('*/*/llm_prompts.jsonl'))
    if not paths:  # not in git (large, rebuilt byte-for-byte from the episode files)
        sys.exit(f'No llm_prompts.jsonl under {root}; run: python3 generate_dataset.py --rebuild-prompts --out {root}')
    for path in paths:
        loc,lev=path.parent.parent.name,path.parent.name
        if (locations and loc not in locations) or (difficulties and lev not in difficulties):continue
        with path.open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if splits and r['split'] not in splits:continue
                if r.get('prompt_version')!=PROMPT_VERSION:
                    sys.exit(f'{path} holds old prompts; run: python generate_dataset.py --rebuild-prompts --out {root}')
                r['location'],r['difficulty']=loc,lev
                rows.append(r)
    return rows


def combo(gt):
    """Request structure: type x distance mode x speed preference (30 combinations)."""
    if gt['speed_mode']=='none':s='none'
    else:s=f"{gt['speed_mode']}-{gt['speed_target']}"+('-cheaper' if gt['speed_wording']=='price' else '')
    return f"{gt['request_type']}|dist-{gt['distance_mode']}|speed-{s}"


def read_jsonl(path):
    if not Path(path).is_file():return []
    with open(path,encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path,rows):
    with open(path,'a',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')


# ---------------------------------------------------------------- API bodies

def make_body(cfg,instructions,user_text,json_mode=False):
    if cfg['endpoint']=='responses':
        body={'model':cfg['model'],'instructions':instructions,'input':user_text,
              'max_output_tokens':cfg['max_output_tokens']}
        if cfg['reasoning_effort']!='omit':body['reasoning']={'effort':cfg['reasoning_effort']}
        if json_mode:body['text']={'format':{'type':'json_object'}}
    else:
        body={'model':cfg['model'],'messages':[{'role':'system','content':instructions},
                                                {'role':'user','content':user_text}],
              'max_completion_tokens':cfg['max_output_tokens']}
        if cfg['reasoning_effort']!='omit':body['reasoning_effort']=cfg['reasoning_effort']
        if json_mode:body['response_format']={'type':'json_object'}
    return body


def endpoint_url(cfg):
    return '/v1/responses' if cfg['endpoint']=='responses' else '/v1/chat/completions'


HINTS={'hard->soft':'a HARD item sounded optional; make it clearly non-negotiable',
       'soft->hard':'a SOFT item sounded required; make it clearly optional',
       'none->':'a condition that is not in the request was added; leave it out',
       '->none':'an item of the request was missing or too vague; state it explicitly',
       'unexpected_speed_or_price':'a charger speed or price condition was added although the request has none; leave it out',
       'unexpected_distance':'a distance condition was added although the request has none; leave it out',
       'unexpected_duration':'a duration was added although the request asks for energy; leave it out',
       'unexpected_energy':'an energy amount was added although the request asks for time; leave it out',
       'extra_number':'a number that is not in the request was added; use only the given numbers',
       'energy_amount':'the energy amount was missing or changed; state it exactly',
       'duration_amount':'the charging duration was missing or changed; state it exactly',
       'distance_limit':'the distance limit was missing or changed; state it exactly',
       '_missing':'the charger speed/price preference was missing; state it',
       'v_energy':'the energy amount was unclear; state it exactly',
       'v_duration':'the charging duration was unclear; state it exactly',
       'v_distance_limit':'the distance limit was unclear; state it exactly',
       'v_request_type':'it was unclear whether the driver asks for energy or for time'}


def retry_hint(fails):
    """Short feedback for a re-sent rewrite, from the failures of the previous attempt."""
    out=[]
    for f in fails:
        if f.startswith(('api_error','verify_api_error','not_verified')):continue  # not the text's fault
        h=next((v for k,v in HINTS.items() if k in f),None) or f'check failed: {f}'
        if h not in out:out.append(h)
    return '; '.join(out)


def stage_body(cfg,stage,row,text=None):
    if stage=='rewrite':
        user='Request:\n'+row['input_text']
        if text:user+='\n\nA previous version was rejected: '+text+'. Write a corrected version.'
        return make_body(cfg,row['instructions'],user)
    return make_body(cfg,VERIFY_INSTRUCTIONS,'Driver\'s message:\n'+text,json_mode=True)


def extract(body):
    """(text, usage) from a chat.completions or responses body (dict)."""
    if 'choices' in body:
        text=body['choices'][0]['message'].get('content') or ''
        u=body.get('usage') or {}
        usage={'in':u.get('prompt_tokens',0),'out':u.get('completion_tokens',0),
               'reasoning':(u.get('completion_tokens_details') or {}).get('reasoning_tokens',0) or 0}
    else:
        text=''.join(c.get('text','') for item in body.get('output',[]) if item.get('type')=='message'
                     for c in item.get('content',[]) if c.get('type')=='output_text')
        u=body.get('usage') or {}
        usage={'in':u.get('input_tokens',0),'out':u.get('output_tokens',0),
               'reasoning':(u.get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0}
    return text.strip(),usage


def client():
    try:
        from openai import OpenAI
    except ImportError:sys.exit('pip install openai')
    import os
    if not os.environ.get('OPENAI_API_KEY'):sys.exit('OPENAI_API_KEY is not set')
    return OpenAI(max_retries=6,timeout=120)


def call(cl,cfg,body):
    if cfg['endpoint']=='responses':return cl.responses.create(**body).model_dump()
    return cl.chat.completions.create(**body).model_dump()


# ---------------------------------------------------------------- checks

NUM=r'(\d+(?:\.\d+)?)'
WORDS={
    'fast':r'\b(fast|faster|fastest|rapid|quick|quicker|high[- ]power(ed)?|dc)\b',
    'slow':r'\b(slow|slower|standard|regular|level[- ]?2|low(er)?[- ]power(ed)?)\b',
    'price':r'\b(cheap|cheaper|cheapest|prices?|priced|pricing|costs?|costing|expensive|afford|affordable|budget|rates?|inexpensive|economical)\b',
}


def rule_failures(text,gt):
    """Deterministic checks: right numbers with units, nothing invented, speed wording present."""
    t=text.lower().replace('‑','-');fails=[];used=[]
    if not t:return ['empty']
    if gt['request_type']=='energy':
        ok=False
        for m in re.finditer(NUM+r'\s*(?:kwh|kilowatt[- ]hours?)',t):
            used.append(m.span(1))
            if abs(float(m.group(1))-gt['energy_kwh'])<=.006:ok=True
        if not ok:fails.append('energy_amount')
        if re.search(r'\b(hours?|hrs?|minutes?|mins?)\b',t):fails.append('unexpected_duration')
    else:
        cands=[];spans=[]
        for m in re.finditer(NUM+r'\s*(?:hours?|hrs?|h)\b(?:,?\s*(?:and\s*)?'+NUM+r'\s*(?:minutes?|mins?|m)\b)?',t):
            cands.append(float(m.group(1))+(float(m.group(2))/60 if m.group(2) else 0))
            used.append(m.span(1));spans.append(m.span())
            if m.group(2):used.append(m.span(2))
        for m in re.finditer(NUM+r'\s*(?:minutes?|mins?)\b',t):
            if not any(a<=m.start()<b for a,b in spans):cands.append(float(m.group(1))/60);used.append(m.span(1))
        if not any(abs(c-gt['duration_h'])<=.02 for c in cands):fails.append('duration_amount')
        if 'kwh' in t or 'kilowatt' in t:fails.append('unexpected_energy')
    miles=list(re.finditer(NUM+r'\s*(?:miles?|mi)\b',t))
    if gt['distance_mode']=='none':
        if miles or re.search(r'\b(miles?|km|kilomet)',t):fails.append('unexpected_distance')
    else:
        for m in miles:used.append(m.span(1))
        if not any(abs(float(m.group(1))-gt['distance_limit'])<=.0051 for m in miles):fails.append('distance_limit')
    for m in re.finditer(r'\d+(?:\.\d+)?',t):
        if not any(a<=m.start()<b for a,b in used):fails.append('extra_number:'+m.group());break
    has={k:bool(re.search(p,t)) for k,p in WORDS.items()}
    if gt['speed_mode']=='none':
        if any(has.values()):fails.append('unexpected_speed_or_price')
    elif gt['speed_target']=='fast':
        if not has['fast']:fails.append('speed_fast_missing')
    elif gt['speed_wording']=='price':
        if not has['price']:fails.append('price_wording_missing')
    elif not has['slow']:fails.append('speed_slow_missing')
    return fails


def verify_failures(parsed_text,gt):
    """Compare the blind parse with the ground truth."""
    try:p=json.loads(parsed_text)
    except (json.JSONDecodeError,TypeError):return ['verify_not_json']
    f=[]
    def num(x):
        try:return float(x)
        except (TypeError,ValueError):return math.nan
    if p.get('request_type')!=gt['request_type']:f.append('v_request_type')
    elif gt['request_type']=='energy' and not abs(num(p.get('energy_kwh'))-gt['energy_kwh'])<=.006:f.append('v_energy')
    elif gt['request_type']=='time' and not abs(num(p.get('duration_hours'))-gt['duration_h'])<=.02:f.append('v_duration')
    if p.get('distance_mode')!=gt['distance_mode']:f.append(f"v_distance_mode:{gt['distance_mode']}->{p.get('distance_mode')}")
    elif gt['distance_mode']!='none' and not abs(num(p.get('distance_limit_miles'))-gt['distance_limit'])<=.0051:
        f.append('v_distance_limit')
    if p.get('speed_mode')!=gt['speed_mode']:f.append(f"v_speed_mode:{gt['speed_mode']}->{p.get('speed_mode')}")
    elif gt['speed_mode']!='none' and p.get('speed_target')!=gt['speed_target']:
        f.append(f"v_speed_target:{gt['speed_target']}->{p.get('speed_target')}")
    return f


# ---------------------------------------------------------------- run folder

def load_state(run):
    path=Path(run)/'state.json'
    if not path.is_file():sys.exit(f'No run at {run}; start with prepare')
    state=json.loads(path.read_text())
    if not Path(state['root']).is_dir():  # absolute path from another computer: use this checkout's copy
        local=Path(__file__).resolve().parent/Path(state['root']).name
        if local.is_dir():state['root']=str(local)
    state['run']=str(Path(run))
    return state


def save_state(run,state):
    Path(run).mkdir(parents=True,exist_ok=True)
    (Path(run)/'state.json').write_text(json.dumps(state,indent=2))


def results(run,stage):
    """{(uid, attempt): row} of collected results; later rows replace earlier ones."""
    return {(r['uid'],r['attempt']):r for r in read_jsonl(Path(run)/f'{stage}_results.jsonl')}


def selected_rows(state):
    rows=load_prompts(state['root'],state['locations'],state['difficulties'],state['splits'])
    if state.get('skip_unconstrained'):
        rows=[r for r in rows if not (r['structured_ground_truth']['distance_mode']=='none'
                                      and r['structured_ground_truth']['speed_mode']=='none')]
    if state.get('uids') is not None:
        keep=set(state['uids']);rows=[r for r in rows if r['uid'] in keep]
    return rows


def in_flight(state,stage):
    """uids already written to a batch file of this stage whose results are not collected yet."""
    out=set()
    for ch in state['chunks']:
        if ch['stage']==stage and not ch['collected']:
            with open(Path(state['run'])/ch['file'],encoding='utf-8') as f:
                for line in f:out.add(json.loads(line)['custom_id'].split('|')[1])
    return out


def pending_jobs(state,stage,retry=False):
    """(row, attempt, text) still to be sent for this stage; never repeats requests already in a batch."""
    run=state['run'];rw=results(run,'rewrite')
    busy=in_flight(state,stage);rows=[r for r in selected_rows(state) if r['uid'] not in busy]
    if stage=='rewrite':
        tried=defaultdict(list)
        for (uid,att) in rw:tried[uid].append(att)
        if not retry:return [(r,1,None) for r in rows if r['uid'] not in tried]
        done=final_status(state,rows)
        def needs(uid):  # never tried, or failed for a reason other than 'verification still pending'
            d=done.get(uid)
            return d is None or (not d['passed'] and (d['rule_failures'] or d['verify_failures']!=['not_verified']))
        return [(r,max(tried.get(r['uid'],[0]))+1,
                 retry_hint(done[r['uid']]['rule_failures']+done[r['uid']]['verify_failures']) if r['uid'] in done else None)
                for r in rows if needs(r['uid'])]
    vf=results(run,'verify');by_uid={r['uid']:r for r in rows};jobs=[]
    for (uid,att),res in rw.items():
        if (uid in by_uid and (uid,att) not in vf and res.get('text') and not res.get('error')
                and not rule_failures(res['text'],by_uid[uid]['structured_ground_truth'])):  # verify only rule-clean texts
            jobs.append((by_uid[uid],att,res['text']))
    return jobs


def final_status(state,rows):
    rw=results(state['run'],'rewrite');vf=results(state['run'],'verify');attempts=defaultdict(list)
    for (uid,att),r in rw.items():attempts[uid].append(att)
    out={}
    for r in rows:
        gt=r['structured_ground_truth'];best=None
        for att in sorted(attempts.get(r['uid'],[])):
            res=rw[(r['uid'],att)];text=res.get('text') or ''
            rf=['api_error:'+str(res['error'])[:80]] if res.get('error') else rule_failures(text,gt)
            v=vf.get((r['uid'],att))
            vfl=[] if rf else ['not_verified'] if v is None else (['verify_api_error'] if v.get('error') else verify_failures(v.get('text'),gt))
            cand={'uid':r['uid'],'episode_uid':r['episode_uid'],'location':r['location'],
                  'difficulty':r['difficulty'],'split':r['split'],'combo':combo(gt),'attempt':att,
                  'text':text,'template_text':r['template_text'],'passed':not rf and not vfl,
                  'rule_failures':rf,'verify_failures':vfl,'model':res.get('model'),
                  'prompt_version':r['prompt_version']}
            if best is None or cand['passed'] or not best['passed']:best=cand
            if best['passed']:break
        if best:out[r['uid']]=best
    return out


# ---------------------------------------------------------------- commands

def cfg_from(a):
    return {'model':a.model,'endpoint':a.endpoint,'reasoning_effort':a.reasoning_effort,
            'max_output_tokens':a.max_output_tokens}


def new_state(a,uids=None):
    return {'run':str(Path(a.run)),'root':str(Path(a.root).resolve()),'locations':a.locations,
            'difficulties':a.difficulties,'splits':a.splits,'skip_unconstrained':a.skip_unconstrained,
            'uids':uids,'cfg':cfg_from(a),'chunks':[],'price':{'in':a.price_in,'out':a.price_out}}


def cmd_prepare(a):
    path=Path(a.run)/'state.json'
    state=json.loads(path.read_text()) if path.is_file() else new_state(a)
    if a.model:state['cfg']['model']=a.model
    Path(a.run).mkdir(parents=True,exist_ok=True)
    jobs=pending_jobs(state,a.stage,a.retry)
    if not jobs:print(f'Nothing pending for stage {a.stage}.');save_state(a.run,state);return
    cfg=state['cfg'];k=len(state['chunks'])
    for start in range(0,len(jobs),a.chunk_size):
        part=jobs[start:start+a.chunk_size];name=f'{a.stage}_{k:03d}.jsonl';k+=1
        with open(Path(a.run)/name,'w',encoding='utf-8') as f:
            for row,att,text in part:
                f.write(json.dumps({'custom_id':f"{a.stage}|{row['uid']}|{att}",'method':'POST',
                                    'url':endpoint_url(cfg),'body':stage_body(cfg,a.stage,row,text)})+'\n')
        state['chunks'].append({'file':name,'stage':a.stage,'requests':len(part),'batch_id':None,
                                'status':'prepared','collected':False})
        print(f'{name}: {len(part)} requests')
    save_state(a.run,state)
    print(f'Prepared {len(jobs)} {a.stage} requests for model {cfg["model"]}. Next: submit')


def cmd_submit(a):
    state=load_state(a.run);cl=client();n=0
    for ch in state['chunks']:
        if a.max_batches and n>=a.max_batches:break
        if ch['batch_id'] and not ch['collected']:
            ch['status']=cl.batches.retrieve(ch['batch_id']).status
        if ch['batch_id'] and ch['status']!='failed':continue
        if ch['batch_id']:  # rejected (e.g. enqueued token limit): nothing ran, send the same file again
            ch.setdefault('failed_batch_ids',[]).append(ch['batch_id'])
            print(f"{ch['file']}: previous batch {ch['batch_id']} failed, resubmitting")
        up=cl.files.create(file=open(Path(a.run)/ch['file'],'rb'),purpose='batch')
        b=cl.batches.create(input_file_id=up.id,endpoint=endpoint_url(state['cfg']),completion_window='24h',
                            metadata={'run':Path(a.run).name,'file':ch['file']})
        ch.update(batch_id=b.id,status=b.status,input_file_id=up.id);n+=1
        save_state(a.run,state);print(f"{ch['file']} -> {b.id} ({b.status})")
    left=sum(1 for c in state['chunks'] if not c['batch_id'] or c['status']=='failed')
    print(f'Submitted {n} batch(es); {left} still unsubmitted or failed.')


def cmd_status(a):
    state=load_state(a.run);cl=client()
    for ch in state['chunks']:
        if not ch['batch_id']:print(f"{ch['file']}: not submitted");continue
        b=cl.batches.retrieve(ch['batch_id']);ch['status']=b.status
        rc=b.request_counts
        print(f"{ch['file']}: {b.status}  done {rc.completed}/{rc.total}  failed {rc.failed}"
              +('  (collected)' if ch['collected'] else ''))
        if b.errors and b.errors.data:print('   errors:',[e.message for e in b.errors.data][:3])
    save_state(a.run,state)


def parse_output_line(line):
    stage,uid,att=line['custom_id'].split('|');resp=line.get('response') or {}
    row={'uid':uid,'attempt':int(att),'stage':stage}
    if line.get('error') or resp.get('status_code')!=200:
        row['error']=line.get('error') or (resp.get('body') or {}).get('error') or resp.get('status_code')
        return row
    text,usage=extract(resp['body']);row.update(text=text,usage=usage,model=resp['body'].get('model'))
    return row


def cmd_collect(a):
    state=load_state(a.run);cl=client()
    for ch in state['chunks']:
        if not ch['batch_id'] or ch['collected']:continue
        b=cl.batches.retrieve(ch['batch_id']);ch['status']=b.status
        if b.status not in ('completed','expired','cancelled'):print(f"{ch['file']}: {b.status}, not ready");continue
        rows=[]
        for fid in (b.output_file_id,b.error_file_id):
            if fid:rows+=[parse_output_line(json.loads(l)) for l in cl.files.content(fid).text.splitlines() if l.strip()]
        append_jsonl(Path(a.run)/f"{ch['stage']}_results.jsonl",rows)
        ch['collected']=True;save_state(a.run,state)
        print(f"{ch['file']}: collected {len(rows)} ({sum(1 for r in rows if r.get('error'))} errors)")


def cmd_finalize(a,quiet=False):
    state=load_state(a.run);rows=selected_rows(state);fin=final_status(state,rows)
    out=Path(a.run)
    with open(out/'llm_rewrites.jsonl','w',encoding='utf-8') as f:
        for r in rows:
            if r['uid'] in fin:f.write(json.dumps(fin[r['uid']],ensure_ascii=False)+'\n')
    done=list(fin.values());passed=[d for d in done if d['passed']]
    reasons=Counter(x.split(':')[0] if x.startswith(('api_error','extra_number')) else x
                    for d in done if not d['passed'] for x in d['rule_failures']+d['verify_failures'])
    by_combo=defaultdict(lambda:[0,0])
    for d in done:by_combo[d['combo']][0]+=d['passed'];by_combo[d['combo']][1]+=1
    usage=Counter()
    for stage in STAGES:
        for r in results(a.run,stage).values():
            for k,v in (r.get('usage') or {}).items():usage[f'{stage}_{k}']+=v
    summary={'selected':len(rows),'with_result':len(done),'passed':len(passed),
             'pass_rate':len(passed)/len(done) if done else None,
             'missing':len(rows)-len(done),'failure_reasons':dict(reasons.most_common()),
             'pass_rate_by_combo':{k:f'{p}/{n}' for k,(p,n) in sorted(by_combo.items())},
             'token_usage':dict(usage),'model':state['cfg']['model']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'failed_uids.txt').write_text(''.join(r['uid']+'\n' for r in rows
                                               if r['uid'] not in fin or not fin[r['uid']]['passed']))
    if not quiet:
        print(json.dumps({k:summary[k] for k in ('selected','with_result','passed','pass_rate','missing',
                                                  'failure_reasons')},indent=2))
        print(f'Wrote {out}/llm_rewrites.jsonl, summary.json, failed_uids.txt')
    return summary,fin


def run_realtime(state,stage,workers,retry=False):
    cl=client();cfg=state['cfg'];jobs=pending_jobs(state,stage,retry)
    def one(job):
        row,att,text=job
        try:
            body=call(cl,cfg,stage_body(cfg,stage,row,text));t,usage=extract(body)
            return {'uid':row['uid'],'attempt':att,'stage':stage,'text':t,'usage':usage,'model':body.get('model')}
        except Exception as e:  # noqa: BLE001 - recorded per request, the run continues
            return {'uid':row['uid'],'attempt':att,'stage':stage,'error':f'{type(e).__name__}: {e}'[:300]}
    with ThreadPoolExecutor(workers) as pool:out=list(pool.map(one,jobs))
    append_jsonl(Path(state['run'])/f'{stage}_results.jsonl',out)
    return out


def probe_effort(cl,cfg):
    """First reasoning_effort the model accepts (lowest cost first)."""
    cands=[cfg['reasoning_effort']] if cfg['reasoning_effort']!='auto' else ['none','minimal','low','omit']
    for eff in cands:
        c=dict(cfg,reasoning_effort=eff)
        try:
            call(cl,c,make_body(c,'Reply with OK.','ping'));return eff
        except Exception as e:  # noqa: BLE001
            msg=str(e)
            if 'model' in msg.lower() and ('not found' in msg.lower() or 'does not exist' in msg.lower()):
                sys.exit(f'Model {cfg["model"]!r} is not available to this API key: {msg[:300]}')
            print(f'  reasoning_effort={eff!r} rejected: {msg[:160]}')
    sys.exit('No reasoning_effort setting accepted; see errors above')


def cmd_pilot(a):
    rows=load_prompts(a.root,a.locations,a.difficulties,a.splits)
    groups=defaultdict(list)
    for r in rows:groups[combo(r['structured_ground_truth'])].append(r)
    rng=random.Random(a.seed)
    uids=[r['uid'] for k in sorted(groups) for r in rng.sample(groups[k],min(a.per_combo,len(groups[k])))]
    if Path(a.run).exists() and any(Path(a.run).iterdir()):sys.exit(f'{a.run} exists; choose another --run')
    state=new_state(a,uids);save_state(a.run,state)
    cl=client();t0=time.time()
    state['cfg']['reasoning_effort']=probe_effort(cl,state['cfg']);save_state(a.run,state)
    print(f"Pilot: {len(uids)} requests ({len(groups)} combos x {a.per_combo}), model {a.model}, "
          f"endpoint {a.endpoint}, reasoning_effort {state['cfg']['reasoning_effort']}")
    for stage in STAGES:
        out=run_realtime(state,stage,a.workers)
        print(f'  {stage}: {len(out)} calls, {sum(1 for r in out if r.get("error"))} errors, {time.time()-t0:.0f}s')
    for attempt in range(a.retries):
        if not pending_jobs(state,'rewrite',retry=True):break
        run_realtime(state,'rewrite',a.workers,retry=True);run_realtime(state,'verify',a.workers)
        print(f'  retry {attempt+1} done')
    summary,fin=cmd_finalize(a,quiet=True)
    first=[r for r in results(a.run,'rewrite').values() if r['attempt']==1]
    first_pass=sum(1 for r in first if fin.get(r['uid'],{}).get('passed') and fin[r['uid']]['attempt']==1)
    report_cost(summary,len(uids),state['price'])
    print(f"\nFirst-try pass {first_pass}/{len(first)}; after retries {summary['passed']}/{summary['selected']}")
    print('Failure reasons (final):',summary['failure_reasons'] or 'none')
    ex=rng.sample(list(fin.values()),min(12,len(fin)))
    print('\nExamples:')
    for d in ex:print(f"  [{d['combo']}] {'OK ' if d['passed'] else 'BAD'} {d['text']}")
    bad=[d for d in fin.values() if not d['passed']]
    if bad:
        print('\nFailures:')
        for d in bad:print(f"  [{d['combo']}] {d['rule_failures']+d['verify_failures']}\n     {d['text']}")
    print(f'\nFull details: {a.run}/llm_rewrites.jsonl, summary.json')


def report_cost(summary,n,price):
    u=summary['token_usage']
    tin=u.get('rewrite_in',0)+u.get('verify_in',0);tout=u.get('rewrite_out',0)+u.get('verify_out',0)
    calls=n
    per=(tin*price['in']+tout*price['out'])/1e6/max(calls,1)
    print(f"\nTokens: in {tin}, out {tout} (reasoning {u.get('rewrite_reasoning',0)+u.get('verify_reasoning',0)}); "
          f"standard-price cost ${per*calls:.4f}")
    print(f"Projected for 104,664 requests incl. verify and retries: standard ${per*104664:.2f}, "
          f"Batch API ${per*104664/2:.2f}")


def build_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='cmd',required=True)
    def common(sp,scope=True,model=True):
        sp.add_argument('--run',required=True,help='Run folder, e.g. llm_runs/full')
        if scope:
            sp.add_argument('--root',default='generated_5am')
            sp.add_argument('--locations',nargs='+');sp.add_argument('--difficulties',nargs='+')
            sp.add_argument('--splits',nargs='+')
            sp.add_argument('--skip-unconstrained',action='store_true',
                            help='Leave requests with no distance and no speed condition on the template text')
        if model:
            sp.add_argument('--model',default='gpt-6-luna')
            sp.add_argument('--endpoint',choices=('chat','responses'),default='chat')
            sp.add_argument('--reasoning-effort',default='none',
                            help='none/minimal/low/... or omit; pilot also accepts auto')
            sp.add_argument('--max-output-tokens',type=int,default=1000)
            sp.add_argument('--price-in',type=float,default=.10,help='USD per 1M input tokens, standard tier')
            sp.add_argument('--price-out',type=float,default=.50,help='USD per 1M output tokens, standard tier')
    sp=sub.add_parser('pilot',help='real-time stratified sample: rewrite, verify, report');common(sp)
    sp.add_argument('--per-combo',type=int,default=7);sp.add_argument('--seed',type=int,default=0)
    sp.add_argument('--workers',type=int,default=8);sp.add_argument('--retries',type=int,default=2)
    sp.set_defaults(fn=cmd_pilot)
    sp=sub.add_parser('prepare',help='write Batch API input files');common(sp)
    sp.add_argument('--stage',choices=STAGES,required=True)
    sp.add_argument('--retry',action='store_true',help='rewrite stage: re-send failed or missing requests')
    sp.add_argument('--chunk-size',type=int,default=20000,help='requests per batch (API limit 50,000)')
    sp.set_defaults(fn=cmd_prepare)
    for name,fn in (('submit',cmd_submit),('status',cmd_status),('collect',cmd_collect),('finalize',cmd_finalize)):
        sp=sub.add_parser(name);common(sp,scope=False,model=False);sp.set_defaults(fn=fn)
        if name=='submit':sp.add_argument('--max-batches',type=int,default=0,help='0 = all')
    return p


if __name__=='__main__':
    args=build_parser().parse_args()
    args.fn(args)
