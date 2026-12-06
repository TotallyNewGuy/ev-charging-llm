#!/usr/bin/env python3
"""In-context zero/few-shot baseline: the untrained instruct model answers with an option label.

For every decision, k solved examples are drawn from training-set oracle states with the same
request structure (combo), shown with the oracle's answer, followed by the live state. The pool comes
from the same location and difficulty when run per group. --select random (default) draws them at
random; --select similar takes the k most similar ones: nearest arrival time, the same weekday/weekend
type, and the most similar free/busy pattern of the chargers. The answer
is read from the next-token probabilities of the legal labels ("0".."9", "R"), so it is always a
legal option. No weights are changed.

  python fewshot.py --k 0 --out results/zeroshot
  python fewshot.py --k 4 --out results/fewshot_k4
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from common import INSTRUCTION, load_episodes, oracle_states, option_letter, render_state, set_seed, write_csv
from rollout import compare_table, evaluation_rows, run_policy, stratified_subset

SYSTEM = (INSTRUCTION + ' Hard requirements ("must", "no more than", "has to") rule a charger out; '
          'preferences only make a charger better. A busy charger cannot be used. '
          'Answer with the option label only: a charger number, or R to reject.')


def strip_instruction(text):
    return text.split('\n', 1)[1]          # the instruction goes into the system message once


def state_key(env):
    """(arrival hour since day start, weekend?, free/busy pattern of the chargers) of the current decision."""
    t = env.request['arrival_h']
    free = [r <= t + 1e-10 for r in env.release]
    return t, env.ep['weekday'] >= 5, free


def example_pool(episodes, a):
    pool = defaultdict(list)
    for ep in episodes:
        for env, opt in oracle_states(ep, 'requests', lam=a.lam, symbolic_mask=a.symbolic_mask):
            text, _ = render_state(env, a.show_service_time)
            pool[env.request['combo']].append((strip_instruction(text), option_letter(opt, len(env.chargers)),
                                               state_key(env)))
    return pool


def similar(examples, key, k, rng, w_weekend=2., w_charger=.5):
    """The k examples closest to `key`: |hour difference| + w_weekend x (weekday/weekend mismatch)
    + w_charger x (chargers whose free/busy state differs). Ties are broken at random."""
    t, weekend, free = key
    def dist(ex):
        et, ew, ef = ex[2]
        return abs(et - t) + w_weekend * (ew != weekend) + w_charger * sum(x != y for x, y in zip(ef, free))
    scored = sorted(examples, key=lambda ex: (dist(ex), rng.random()))
    return scored[:k]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--quant', choices=('4bit', 'bf16', 'fp32'), default='4bit')
    p.add_argument('--k', type=int, default=4, help='examples per decision (0 = zero-shot)')
    p.add_argument('--select', choices=('random', 'similar'), default='random',
                   help='how the k examples of the same request type are chosen')
    p.add_argument('--split', default='test')
    p.add_argument('--per-group', type=int, help='evaluate this many episodes per location x difficulty (default all)')
    p.add_argument('--pool-episodes', type=int, default=90, help='training episodes the examples come from')
    p.add_argument('--text-source', choices=('llm', 'template'), default='llm')
    p.add_argument('--symbolic-mask', action='store_true')
    p.add_argument('--show-service-time', action='store_true')
    p.add_argument('--lam', type=float, default=.2)
    p.add_argument('--violation-penalty', type=float, default=1.)
    p.add_argument('--locations', nargs='+')
    p.add_argument('--difficulties', nargs='+')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=2))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if a.quant == '4bit':
        from transformers import BitsAndBytesConfig
        kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                         bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0})
    dtype = torch.bfloat16 if (a.quant != 'fp32' and torch.cuda.is_available()) else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, **kw).eval()
    if a.quant != '4bit' and torch.cuda.is_available():
        lm.to('cuda')
    labels = [str(j) for j in range(10)] + ['R']
    label_ids = []
    for s in labels:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'label {s!r} is not a single token for this tokenizer')
        label_ids.append(ids[0])

    pool = example_pool(load_episodes('train', a.locations, a.difficulties, a.text_source, a.pool_episodes, a.seed), a) \
        if a.k else {}
    episodes = load_episodes(a.split, a.locations, a.difficulties, a.text_source)
    if a.per_group:
        episodes = stratified_subset(episodes, a.per_group, a.seed)
    rng = random.Random(a.seed)

    def chat(state_text, env):
        cands = pool.get(env.request['combo'], [])
        if not a.k:
            shots = []
        elif a.select == 'similar':
            shots = similar(cands, state_key(env), a.k, rng)[::-1]     # the most similar one right before the query
        else:
            shots = rng.sample(cands, min(a.k, len(cands)))
        body = ''.join(f'Example {i + 1}:\n{t} {ans}\n\n' for i, (t, ans, _) in enumerate(shots))
        body += ('Now decide:\n' if shots else '') + strip_instruction(state_text)
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': body}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def policy(prompts, envs):
        texts = [chat(pr[0], e) for pr, e in zip(prompts, envs)]
        enc = tok(texts, return_tensors='pt', padding=True).to(lm.device)
        with torch.no_grad():
            logits = lm(**enc, logits_to_keep=1).logits[:, -1, :].float()   # only the next-token row
        opts = []
        for i, (_, ends, mask) in enumerate(prompts):
            n_ch = len(ends) - 1
            cand = list(range(n_ch)) + [n_ch]
            scores = [logits[i, label_ids[j] if j < n_ch else label_ids[10]].item() if mask[j] else -1e9 for j in cand]
            opts.append(max(range(len(cand)), key=lambda j: scores[j]))
        return {'options': opts}

    t0 = time.time()
    env_kw = dict(lam=a.lam, violation_penalty=a.violation_penalty, symbolic_mask=a.symbolic_mask)
    envs, _ = run_policy(policy, episodes, env_kw, a.batch_size, a.show_service_time)
    rows = evaluation_rows(envs, a.split)
    write_csv(out / 'episodes.csv', rows)
    table = compare_table(rows)
    write_csv(out / 'summary.csv', table)
    (out / 'meta.json').write_text(json.dumps({'name': f'fewshot-k{a.k}', 'select': a.select, 'model': a.model, 'split': a.split,
                                               'text_source': a.text_source, 'symbolic_mask': a.symbolic_mask,
                                               'episodes': len(episodes)}, indent=2))
    print(f'{len(episodes)} episodes in {time.time() - t0:.0f}s')
    for r in table:
        print({k: r[k] for k in ('location', 'difficulty', 'acceptance', 'violation_rate', 'reward_requests',
                                 'share_of_oracle', 'greedy_reward_requests')})


if __name__ == '__main__':
    main()
