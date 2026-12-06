# Online EV charger allocation from natural-language requests

Drivers arrive one at a time and describe their charging needs in their own words, e.g.

> "Could I get 29.40 kWh of charging, please? I'd prefer a charger within 1.71 miles of my destination, and it must be a fast charger."

An assistant must immediately send each driver to a free charger or reject the request. This repository contains:

- **a benchmark generator**: synthetic charging days based on real sessions, a MILP that computes the best plan in hindsight, and an LLM step that rewrites every request into natural language and checks it;
- **LLM policies**: Qwen2.5-1.5B-Instruct trained per location and difficulty with prompting (zero/few-shot), supervised fine-tuning on the oracle's decisions (SFT) and reinforcement learning (PPO), with head-only or LoRA adaptation.

Every policy is scored with the same reward: 0 for a rejection, −1 for a charger that breaks a hard condition, and 1 + 0.2·(2s − 1) for a feasible charger, where s ∈ [0, 1] is how well it meets the driver's soft wishes.

## Repository layout

```
dataset/                     benchmark generation (CPU only)
  generate_dataset.py        charging days, chargers and structured requests (+ template sentences)
  config.json                default generator settings (3 locations x 3 difficulties x 7 weekdays x 24 weeks)
  charging_sessions.csv      real charging sessions of Baek et al. (2024), the source of arrivals and demand
  scoring.py                 shared definitions: hard constraints, service time, satisfaction, reward
  milp/                      hindsight-optimal oracle (scipy HiGHS)
  quality_metrics.py         dataset checks and the greedy baseline
  llm_rewrite.py             LLM rewrite of every request + rule checks + blind read-back (OpenAI API, optional)
  export_llm_text.py         joins texts, oracle and greedy actions into llm_text_dataset/
  test_dataset.py            regression tests
training/                    LLM policies (GPU)
  common.py                  environment, prompt, data loading
  model.py                   4-bit backbone, head-only or LoRA, option/value heads
  train_sft.py, train_ppo.py, fewshot.py, evaluate.py, compare.py
  run_all.py                 runs the whole experiment matrix (settings in experiments.toml)
```

## 1. Build the benchmark

Python 3.10+ (3.11 for training).

```bash
cd dataset
pip install -r requirements.txt
python test_dataset.py                       # optional: regression tests

python generate_dataset.py                   # -> dataset/generated_5am/  (1,512 days, 104,664 requests)
python milp/solve_dataset.py --workers 8     # hindsight-optimal actions -> generated_5am/*/*/oracle_*.jsonl
```

### Optional: rewrite the requests with an LLM

Without this step, every request keeps its template sentence ("I need 7.54 kWh of charging. The distance must be at most 1.50 miles. I require a fast charger."), and everything below still works.

The rewrite uses the OpenAI Batch API (about $5 for all requests with the default model). Each text is accepted only if rule checks and a blind read-back (a second call that recovers the structured request from the text alone) both match the original.

```bash
export OPENAI_API_KEY=...
python llm_rewrite.py pilot   --run llm_runs/pilot     # optional: a few requests per type, real time, prints a cost estimate

python llm_rewrite.py prepare --run llm_runs/full --stage rewrite
python llm_rewrite.py submit  --run llm_runs/full      # repeat status / collect / submit until all batches are collected
python llm_rewrite.py status  --run llm_runs/full
python llm_rewrite.py collect --run llm_runs/full
python llm_rewrite.py prepare --run llm_runs/full --stage verify   # then the same submit / status / collect loop
python llm_rewrite.py finalize --run llm_runs/full     # pass rates and failure reasons
```

Run `python llm_rewrite.py <command> --help` for all options (model, chunk size, retry round). Batches finish on OpenAI's servers within 24 h; repeating any command is safe.

### Export the dataset used for training

```bash
python export_llm_text.py                    # -> llm_text_dataset/ (LLM text if accepted, else template)
```

## 2. Train and evaluate the policies

A CUDA GPU is required. We used one RTX 5060 Ti (16 GB); PPO with LoRA (minibatch 32) peaks at about 11 GB. On an 8 GB GPU, pass `--minibatch 8` to `train_ppo.py`.

```bash
cd training
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the CUDA build for your GPU
pip install -r requirements.txt
# exact versions of our environment: requirements-lock.txt (torch 2.15 + CUDA 13.2)
```

The model (Qwen/Qwen2.5-1.5B-Instruct) is downloaded from Hugging Face on first use.

### Everything with one command

```bash
python run_all.py --dry-run          # list the jobs and their exact commands
python run_all.py                    # default stages of experiments.toml, all 9 location x difficulty cells
```

Each job trains one model per cell, picks the best checkpoint on the cell's development days, and evaluates it on the test days. Progress goes to `results/progress.log`, a table of all methods to `results/comparison.csv`, and the full output of each job to `logs/`. Finished jobs are skipped, so the same command resumes after an interruption. All settings live in `experiments.toml`.

### Stages and methods

| Stage | Methods (result folders) |
|---|---|
| `fewshot` | `zeroshot`; `fewshot_k4` and `fewshot_k4_similar` (4 examples chosen at random or by similarity) |
| `sft` | `sft_head` (frozen LLM, 5 epochs), `sft_lora` (LoRA, 3 epochs) |
| `ppo` | `ppo_head` and `ppo_lora` (from scratch), `ppo_lora_from_sft` (starting from `sft_lora`) |
| `symbolic` | `sft_lora_sym`, `ppo_head_sym`: ablation in which chargers that break a hard condition are masked |
| `curve` | `sft_lora_ep{n}`: SFT on n = 1, 5, 20, 100 training days |
| `ppo_curve` | `ppo_lora_ep{n}[_s{seed}]`: PPO from scratch on the same days, 3 seeds |
| `ppo_cont` | `ppo_lora_ep100_cont`: continues the 100-day PPO run for 140 more iterations |

The first five stages are the defaults and run in all 9 cells. `ppo_lora_from_sft` needs `sft_lora`, and `ppo_cont` needs `ppo_curve`. We ran the last two stages on the hardest cell only:

```bash
python run_all.py --stages ppo_curve ppo_cont --cells public_area/hard
python run_all.py --stages ppo --cells public_area/hard --methods ppo_lora    # a single method
```

Measured training times on one RTX 5060 Ti for the hardest cell (public_area/hard): SFT LoRA about 2 h, PPO LoRA from scratch 5 to 7.5 h, PPO LoRA from SFT about 4 h, PPO head-only about 4.5 h, few-shot about 6 min. Easier cells have fewer requests and run faster.

### Baselines and single runs

```bash
python evaluate.py --baseline greedy --out results/greedy
python evaluate.py --baseline oracle_requests --out results/oracle

python train_sft.py --mode lora --locations company --difficulties hard --out runs/sft_lora/company_hard
python evaluate.py --checkpoint runs/sft_lora/company_hard/best --out results/sft_lora/company_hard
python compare.py results/*                    # one table across methods (add --by-group for every cell)
```

Every script has `--help`. Useful options: `--symbolic-mask` (mask chargers that break a hard condition), `--text-source template` (template sentences instead of LLM texts), `--quant bf16` (no 4-bit quantisation on a larger GPU), `--model` (another Hugging Face model).

## Data source

`dataset/charging_sessions.csv` comes from:

> K. Baek et al. (2024), *A dataset for multi-faceted analysis of electric vehicle charging transactions*, Scientific Data. doi:10.1038/s41597-024-02942-9

Arrival profiles, energy amounts and charging durations are estimated from it; chargers, destinations, constraints and texts are synthetic. Please cite the original dataset if you use it.
