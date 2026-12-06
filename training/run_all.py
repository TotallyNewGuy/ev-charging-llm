#!/usr/bin/env python3
"""Run the whole experiment matrix with one command, and log every finished job.

  python run_all.py                       # everything in experiments.toml
  python run_all.py --dry-run             # only list the jobs (with their commands) and which are done
  python run_all.py --stages fewshot sft --cells apartment/easy company/hard    # override the config
  python run_all.py --stages ppo_curve ppo_cont --cells public_area/hard

All settings (model, cells, epochs, PPO iterations, ...) live in experiments.toml (--config another file);
command-line options override it. Every trained model is tested on the test split of its own group
right after training. One line per job goes to results/progress.log (results/progress_<machine>.log
with --machine) and the matching .csv: [k/N], time taken, test reward, share of oracle, violation
rate, acceptance, and greedy/oracle on the same episodes. results/comparison*.csv are refreshed after
every job. The full output of each job goes to logs/<method>/<scope>.log.

Resumable: a job whose results/<method>/<scope>/summary.csv exists is skipped. A trained but not
yet evaluated model (runs/.../DONE) is only evaluated. A failed job is logged and the run goes on.
Jobs that depend on it, such as PPO from SFT, then fail too. Rerun the same command to retry.
Stop with Ctrl+C at any time.
"""
from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCATIONS = ('apartment', 'company', 'public_area')
DIFFICULTIES = ('easy', 'medium', 'hard')
STAGES = ('fewshot', 'sft', 'ppo', 'symbolic', 'curve', 'ppo_curve', 'ppo_cont')
# ppo_curve (PPO from scratch on the curve's days) and ppo_cont (continue one of those runs) are not in the
# default stages of experiments.toml; we ran them on public_area/hard only.
PY = sys.executable
CONFIG = HERE / 'experiments.toml'


def load_config(path=CONFIG):
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)
    for c in cfg.get('cells', []) + [c for cs in cfg.get('machines', {}).values() for c in cs]:
        check_cell(c)
    return cfg


def check_cell(c):
    loc, _, diff = c.partition('/')
    if loc not in LOCATIONS or diff not in DIFFICULTIES:
        raise SystemExit(f'bad cell {c!r}: use location/difficulty, e.g. apartment/easy')


def jobs_for(stage, scope, cfg):
    """(method, train command or None, evaluation/few-shot command) for one stage and scope."""
    sft, ppo, fs = cfg['sft'], cfg['ppo'], cfg['fewshot']
    extra = shlex.split(cfg.get('extra_args', ''))
    if scope == 'mixed':
        sel, filt, lora_eval = [], [], []
    else:
        loc, diff = scope.rsplit('_', 1)
        filt = ['--locations', loc, '--difficulties', diff]
        sel = filt + ['--eval-per-group', str(sft['eval_per_group'])]
        lora_eval = ['--eval-every', str(sft['lora_eval_every'])]
    m = ['--model', cfg['model']]

    def train(method, script, *args):
        out = f'runs/{method}/{scope}'
        cmd = [PY, script, *args, *extra, '--out', out]
        ev = [PY, 'evaluate.py', '--checkpoint', f'{out}/best', '--out', f'results/{method}/{scope}']
        return method, cmd, ev

    sft_lora = ['--mode', 'lora', '--epochs', str(sft['lora_epochs'])]
    ppo_head = ['--mode', 'head', '--iterations', str(ppo['head']['iterations']),
                '--episodes-per-iter', str(ppo['head']['episodes_per_iter'])]
    ppo_lora = ['--mode', 'lora', '--iterations', str(ppo['lora']['iterations'])]

    if stage == 'fewshot':                  # zero-shot, and k examples chosen at random or by similarity
        jobs = []
        for k in fs['k']:
            for select in (['random'] if k == 0 else fs['select']):
                name = 'zeroshot' if k == 0 else f'fewshot_k{k}' + ('' if select == 'random' else f'_{select}')
                jobs.append((name, None, [PY, 'fewshot.py', *m, '--k', str(k), '--select', select, *filt, *extra,
                                          '--out', f'results/{name}/{scope}']))
        return jobs
    if stage == 'sft':
        return [train('sft_head', 'train_sft.py', *m, '--mode', 'head', '--epochs', str(sft['head_epochs']), *sel),
                train('sft_lora', 'train_sft.py', *m, *sft_lora, *sel, *lora_eval)]
    if stage == 'ppo':                      # from scratch (head-only, LoRA) and LoRA starting from SFT
        f = ppo['from_sft']
        return [train('ppo_head', 'train_ppo.py', *m, *ppo_head, *sel),
                train('ppo_lora', 'train_ppo.py', *m, *ppo_lora, *sel),
                train('ppo_lora_from_sft', 'train_ppo.py', '--init-from', f'runs/sft_lora/{scope}/best',
                      '--iterations', str(f['iterations']), '--critic-warmup', str(f['critic_warmup']),
                      '--ent-coef', str(f['ent_coef']), '--ent-coef-final', str(f['ent_coef']),
                      '--lr', str(f['lr']), *sel)]
    if stage == 'symbolic':                 # ablation: chargers that break a hard condition are masked
        return [train('sft_lora_sym', 'train_sft.py', *m, *sft_lora, '--symbolic-mask', *sel, *lora_eval),
                train('ppo_head_sym', 'train_ppo.py', *m, *ppo_head, '--symbolic-mask', *sel)]
    if stage == 'curve':                    # SFT on the first n of a seeded random selection of training days
        return [train(f'sft_lora_ep{n}', 'train_sft.py', *m, *sft_lora, '--max-train-episodes', str(n),
                      *sel, *lora_eval) for n in cfg['curve']['episodes']]
    if stage == 'ppo_curve':                # PPO from scratch on the same days as the SFT curve, several seeds
        pc = cfg['ppo_curve']
        return [train(f'ppo_lora_ep{n}' + (f'_s{seed}' if seed else ''), 'train_ppo.py', *m, *ppo_lora,
                      '--max-train-episodes', str(n), '--with-replacement', '--seed', str(seed),
                      '--data-seed', str(pc['data_seed']), *sel)
                for seed in pc['seeds'] for n in cfg['curve']['episodes']]
    if stage == 'ppo_cont':                 # continue a finished PPO run from its last checkpoint
        pc = cfg['ppo_cont']
        return [train(f'{pc["from"]}_cont', 'train_ppo.py', '--init-from', f'runs/{pc["from"]}/{scope}/last',
                      '--iterations', str(pc['iterations']), '--max-train-episodes', str(pc['max_train_episodes']),
                      '--with-replacement', '--ent-coef', str(pc['ent_coef']), '--ent-coef-final', str(pc['ent_coef']),
                      *sel)]
    raise ValueError(stage)


def build_jobs(cfg, machine=None, stages=None, cells=None, scope=None, methods=None):
    """[(stage, scope, method, train_cmd, eval_cmd)] in run order, after command-line overrides."""
    scope = scope or cfg.get('scope', 'group')
    if scope == 'mixed':
        scopes = ['mixed']
    else:
        if cells is None and machine:
            if machine not in cfg.get('machines', {}):
                raise SystemExit(f'machine {machine!r} is not in [machines] of the config')
            cells = cfg['machines'][machine]
        cells = cells or cfg.get('cells') or [f'{l}/{d}' for l in LOCATIONS for d in DIFFICULTIES]
        for c in cells:
            check_cell(c)
        scopes = [c.replace('/', '_') for c in cells]
    jobs = [(st, sc, *j) for st in (stages or cfg.get('stages', STAGES)) for sc in scopes
            for j in jobs_for(st, sc, cfg)]
    if methods:
        unknown = set(methods) - {j[2] for j in jobs}
        if unknown:
            raise SystemExit(f'--methods: {", ".join(sorted(unknown))} not among the jobs of these stages')
        jobs = [j for j in jobs if j[2] in methods]
    return jobs


def hms(seconds):
    return str(timedelta(seconds=int(seconds)))


def test_row(method, scope):
    path = HERE / 'results' / method / scope / 'summary.csv'
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if r['location'] == 'ALL':
            return r


def best_dev(method, scope):
    path = HERE / 'runs' / method / scope / 'best_dev_summary.csv'
    if not path.is_file():
        return ''
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if r['location'] == 'ALL':
            return r.get('return_per_request', '')
    return ''


def pct(x):
    return f'{float(x) * 100:.1f}%' if x not in (None, '') else '-'


def run(cmd, logfile):
    with open(logfile, 'a', encoding='utf-8') as f:
        f.write(f'\n===== {datetime.now():%Y-%m-%d %H:%M:%S}  {shlex.join(cmd)}\n')
        f.flush()
        return subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(CONFIG))
    p.add_argument('--machine', help='run only the cells listed for this machine in [machines]')
    p.add_argument('--stages', nargs='+', choices=STAGES, help='override the config')
    p.add_argument('--scope', choices=('group', 'mixed'), help='override the config')
    p.add_argument('--cells', nargs='+', help='override the config, e.g. apartment/easy company/hard')
    p.add_argument('--methods', nargs='+', help='run only these methods, e.g. ppo_lora')
    p.add_argument('--model', help='override the config')
    p.add_argument('--args', help='override extra_args of the config, e.g. "--quant bf16"')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.model:
        cfg['model'] = a.model
    if a.args is not None:
        cfg['extra_args'] = a.args
    jobs = build_jobs(cfg, a.machine, a.stages, a.cells, a.scope, a.methods)
    done = lambda method, scope: (HERE / 'results' / method / scope / 'summary.csv').is_file()  # noqa: E731
    n_done = sum(done(j[2], j[1]) for j in jobs)
    if a.dry_run:
        for k, (stage, scope, method, tr, ev) in enumerate(jobs, 1):
            print(f'[{k:3}/{len(jobs)}] {"done" if done(method, scope) else "todo"}  {stage:8} {method:18} {scope}')
            if not done(method, scope):
                for c in (tr, ev):
                    if c:
                        print('          ' + shlex.join(c[1:]))
        print(f'{n_done}/{len(jobs)} done')
        return

    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    suffix = f'_{a.machine}' if a.machine else ''
    log_txt, log_csv = results / f'progress{suffix}.log', results / f'progress{suffix}.csv'
    fields = ['finished', 'k', 'n', 'stage', 'method', 'scope', 'status', 'train_time', 'eval_time',
              'dev_return_per_request', 'test_episodes', 'reward_requests', 'share_of_oracle', 'violation_rate',
              'acceptance', 'greedy_reward_requests', 'oracle_reward_requests', 'log']
    new_csv = not log_csv.is_file()

    def log(line, row=None):
        print(line, flush=True)
        with open(log_txt, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        if row is not None:
            nonlocal new_csv
            with open(log_csv, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new_csv:
                    w.writeheader()
                    new_csv = False
                w.writerow(row)

    # baselines once (seconds): greedy and oracle on every test episode
    for name, base in (('greedy', 'greedy'), ('oracle', 'oracle_requests')):
        if not (results / name / 'summary.csv').is_file():
            (HERE / 'logs').mkdir(exist_ok=True)
            run([PY, 'evaluate.py', '--baseline', base, '--out', f'results/{name}'], HERE / 'logs' / 'baselines.log')

    t_start = time.time()
    log(f'\n##### {datetime.now():%Y-%m-%d %H:%M:%S}  START  {len(jobs)} jobs, {n_done} already done  '
        f'(config={Path(a.config).name}, machine={a.machine or "-"}, model={cfg["model"]}, '
        f'args={cfg.get("extra_args") or "-"}, ppo iterations head={cfg["ppo"]["head"]["iterations"]} '
        f'lora={cfg["ppo"]["lora"]["iterations"]})')
    for k, (stage, scope, method, train_cmd, eval_cmd) in enumerate(jobs, 1):
        if done(method, scope):
            continue
        logfile = HERE / 'logs' / method / f'{scope}.log'
        logfile.parent.mkdir(parents=True, exist_ok=True)
        tag = f'[{k:3}/{len(jobs)}] {method:18} {scope:18}'
        print(f'{datetime.now():%H:%M:%S} {tag} running ... (log: {logfile.relative_to(HERE)})', flush=True)
        status, t_train, t_eval = 'ok', 0., 0.
        marker = HERE / 'runs' / method / scope / 'DONE'
        if train_cmd and not marker.is_file():
            t0 = time.time()
            rc = run(train_cmd, logfile)
            t_train = time.time() - t0
            if rc == 0:
                marker.write_text(datetime.now().isoformat())
            else:
                status = f'FAILED training (exit {rc})'
        if status == 'ok':
            t0 = time.time()
            rc = run(eval_cmd, logfile)
            t_eval = time.time() - t0
            if rc != 0:
                status = f'FAILED {"evaluation" if train_cmd else "few-shot"} (exit {rc})'
        stamp = f'{datetime.now():%Y-%m-%d %H:%M:%S}'
        times = f'train {hms(t_train)} eval {hms(t_eval)}' if train_cmd else f'run {hms(t_eval)}'
        row = {'finished': stamp, 'k': k, 'n': len(jobs), 'stage': stage, 'method': method, 'scope': scope,
               'status': status, 'train_time': hms(t_train), 'eval_time': hms(t_eval),
               'log': str(logfile.relative_to(HERE))}
        if status == 'ok':
            r = test_row(method, scope)
            dev = best_dev(method, scope)
            row.update(dev_return_per_request=dev, test_episodes=r['episodes'],
                       **{c: r[c] for c in ('reward_requests', 'share_of_oracle', 'violation_rate', 'acceptance',
                                            'greedy_reward_requests', 'oracle_reward_requests')})
            log(f'{stamp}  {tag} DONE  {times} | test reward {float(r["reward_requests"]):.4f} '
                f'(greedy {float(r["greedy_reward_requests"]):.4f}, oracle {float(r["oracle_reward_requests"]):.4f}) '
                f'share {pct(r["share_of_oracle"])}  viol {pct(r["violation_rate"])}  acc {pct(r["acceptance"])}'
                + (f'  dev {float(dev):.4f}' if dev else '') + f'  | total {hms(time.time() - t_start)}', row)
            for by in ([], ['--by-group']):
                subprocess.run([PY, 'compare.py', *[str(d) for d in sorted(results.iterdir()) if d.is_dir()], *by,
                                '--out', f'results/comparison{"_by_group" if by else ""}.csv'],
                               cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            log(f'{stamp}  {tag} {status}  {times}  -> see {logfile.relative_to(HERE)}', row)
    left = sum(not done(j[2], j[1]) for j in jobs)
    log(f'##### {datetime.now():%Y-%m-%d %H:%M:%S}  END  {len(jobs) - left}/{len(jobs)} done, {left} left '
        f'(failed or not run), this run took {hms(time.time() - t_start)}')


if __name__ == '__main__':
    main()
