# LLM-Generated Synthetic Contact Matrices

Fine-tune an LLM (Gemma-2-9B-it, LoRA) on MixIT contact diaries so that, given a respondent's
characteristics, it generates that respondent's full contact diary; aggregate generated diaries into
contact matrices and compare them with observed data. Analysis plan: Google Doc
"Synthetic contact matrices generation".

## Research questions (reference doc)

* **RQ1 - fine-tuning data size.** Nested stratified subsets (10/30/50/80/100%) of the training pool.
  Generate starting from the **excluded** (held-out test) respondents, the **real** (training)
  respondents and a **synthetic** population, and compare with observed data.
* **RQ2 - subgroups.** Report RQ1 metrics separately by age, gender, NUTS1 region, education, income,
  household size and occupation.
* **RQ3 - under-representation.** Training sets in which one subgroup (default: aged 70+) contributes
  0/10/25/50/100% of its members; evaluate on that group's held-out respondents.
* **RQ4 - model size.** Repeat RQ1 (and RQ2) with a larger model of the same family (Gemma-2-27B).

## Pipeline (`contactgen/`)

```text
raw MixIT tables ──build-data──> data/clean/{respondents,contacts}.csv, splits.json, synthpop/
config (YAML) ──train──> runs/<name>/checkpoints + train_log.csv (dev NLL per epoch) + selection.json
              ──sample──> runs/<name>/samples/<population>.{jsonl,parquet}   (LLM via vLLM, or hot-deck)
              ──evaluate──> runs/<name>/metrics/<population>.json (+ bootstrap replicates, RQ2 tables)
```

| module | role |
|---|---|
| `data.py` | clean respondent and contact tables (household composition kept, label typos fixed) |
| `splits.py` | frozen splits: **test** = legacy validation ids (996, never used for selection), **dev** (399, early stopping), **pool** (3,584); nested RQ1 subsets; fixed-size RQ3 sets |
| `synthpop.py` | synthetic population by sequential conditional resampling of the survey (source: test respondents) |
| `codec.py` | versioned text format. `v07` = exp-07 format byte for byte; `v08` = + household members aged 0-17 and 65+ |
| `train.py`, `nll.py` | LoRA SFT; teacher-forced dev NLL each epoch; early stopping; picks the latest epoch within 5% of the dev-NLL minimum |
| `sample.py` | vLLM K-sample generation from merged weights, untruncated T=1 sampling |
| `baselines.py` | hot-deck reference (real donor diaries matched on respondent keys) |
| `metrics.py` | WSMAD, age-matrix MAE (total/home/work/school), R0 ratio, volume TVD and dispersion, C2ST, Cramér's V delta, memorisation; paired or unpaired, cluster-bootstrappable |
| `pipeline.py`, `cli.py` | run stages, Slurm submission, comparisons |

### Usage (from the repo root on abacus)

```bash
# once (CPU job inside the container): clean tables, frozen splits, synthetic population
bash slurm/cpu.sh build "python -m contactgen build-data"

# queue runs (login node). The cluster is shared: contactgen keeps at most 3 jobs in Slurm (running + pending).
# Each run is ONE Slurm job executing its stages in order; the rest waits in queue/queue.json and a small daemon
# (started automatically, exits when the queue is empty) submits the next run when a slot frees up.
python3 -m contactgen submit configs/exp08/rq1/exp08_rq1_llm_p100.yaml configs/exp08/rq1/exp08_rq1_hotdeck_p100.yaml
python3 -m contactgen submit configs/exp08/calib/exp08_cal_p100_cos4_pool3.yaml --stages sample,evaluate \
        --after exp08_cal_p100_cos4_s42,exp08_cal_p100_cos4_s7     # wait for other runs (or job:<slurm id>)
python3 -m contactgen queue status           # items, Slurm states, daemon; queue/daemon.log has the history
python3 -m contactgen queue cancel 7         # or: queue cancel all;  queue retry 7 re-queues a failed item
# ad-hoc CPU jobs (slurm/cpu.sh) refuse to start when 3 project jobs are already in Slurm

# inside the container, e.g. bash slurm/cpu.sh tests "python tests/test_units.py"
python -m contactgen summary --population test
python -m contactgen compare exp08_rq1_llm_p100 exp08_rq1_hotdeck_p100 --population test
python tests/test_units.py        # unit tests
python tests/check_exp07.py       # regression: reproduces exp-07 prompts, completions and leaderboard exactly
```

A run's name is its config file stem; its resolved config is frozen in `runs/<name>/config.yaml`
(re-running with a changed config under the same name is refused).

### Configs

`configs/base.yaml` holds every default (model, LoRA, training, sampling, populations, evaluation,
Slurm). Run configs inherit it and override only what changes (`key: null` removes an inherited block).

```text
configs/exp08/rq1/   exp08_rq1_{llm,hotdeck}_p{10,30,50,80,100}.yaml
configs/exp08/rq3/   exp08_rq3_age70p_{llm,hotdeck}_f{0,10,25,50,100}.yaml
configs/exp08/rq4/   exp08_rq4_gemma27b_p100.yaml   (model not downloaded yet; needs a full H200)
configs/exp08/       exp08_v07_p100.yaml            (ablation: exp-07 prompt without household composition)
configs/dev/         smoke tests
```

### Evaluation protocol

* Every LLM run is reported next to the hot-deck run trained on the same respondents.
* Point estimates pool K diaries per respondent (each respondent counts once). 95% intervals come from a
  cluster bootstrap over respondents (B=200, fixed seed), so two runs evaluated on the same population
  can be compared with paired differences (`contactgen compare`). Intervals are normal (estimate ± 1.96
  bootstrap SE); the bootstrap bias is stored too. L1-type metrics (WSMAD, MAE, TVD) have a noise floor
  above zero even for a perfect generator, which is why the hot-deck reference and paired differences,
  not absolute values, carry the conclusions.
* The test set is touched only for final reporting; checkpoint selection uses dev NLL.
* Known pitfalls are encoded in the code: no per-request vLLM seed (it correlates respondents); run-on
  lines are dropped before parsing (they made the exp-07 regex hang).

## Legacy

`experiments/02_*` … `experiments/07_semantic_causal` and `scripts/` are the earlier pipeline (tag
`legacy-exp07`). Exp 07 is reproduced exactly by `codec v07` + `metrics.py` (see `tests/check_exp07.py`);
`analysis_claude/` holds the Nov 2026 diagnostics of exp 07 (memorisation, hot-deck baseline, K-sampling).
