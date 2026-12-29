# Idiap scripts

Slurm scripts for the Idiap cluster (partition `gpu`, account `balm`). Each
script loads CUDA 12.8 and activates the `duo` conda env itself. Submit from
the repo root, because the scripts use paths relative to it (`main.py`,
`logs/`, `results/`):

```bash
cd /idiap/temp/mnafez/research/duo
sbatch -p gpu -A balm scripts/idiap/<folder>/<script>.sh
```

- Slurm logs go to `logs/slurm_eval/` (evaluation) and `logs/slurm_train/`
  (training, TinyGSM, GSM8K). The scripts in `random_perturbation/`, and
  `step_ablation/duo524b_ft_ctr_reg.sh`, write theirs to
  `results/random_perturbation/`.
- Results go to `results/`. [results/README.md](../../results/README.md)
  describes them and defines the model names used here (DUO-524B,
  DUO-524B-FT, DUO-17B, CTR-Reg, ...). Hydra runs without an explicit output
  path write to `outputs/`.
- Checkpoints are read from `weights/`, `our-cscs-trained-checkpoints/` and
  `outputs/<run>/checkpoints/`.

## `eval/`: sampling and validation of the 17B runs

The sampling scripts run `main.py mode=sample_eval` with 512 steps and
128 x 8 samples of length 512, once with greedy noise removal and once with
the PSI sampler (p = 0.9). They report Gen PPL and entropy.

| Script | Models and settings |
|---|---|
| `sample_eval_latent_noise.sh` | DUO-524B and DUO-17B with `+latent_noise=True` |
| `sample_eval_shortcut_removal.sh` | the shortcut-removal run (`duo-sa-removal-17B`) with `+shortcut_removal=True`, with and without latent noise |
| `sample_eval_ctr_reg.sh` | DUO-17B, `duo-17B-clean-loss-term` (λ = 0.1) and `duo-17B-clean-loss-term-time-dependent` (CTR-Reg λ = 0.1) |
| `validation_nelbo_split.sh` | `mode=ppl_eval` of CTR-Reg and DUO-17B on OWT, LM1B, AG News, arXiv, PubMed and WikiText-103 with `+val_loss_save_path`: the validation NELBO split into clean and corrupted positions, written to `results/validation_nelbo_split/` |

Time limits used:

```bash
sbatch -p gpu -A balm --time=0-08:00:00 scripts/idiap/eval/sample_eval_latent_noise.sh
sbatch -p gpu -A balm --time=0-08:00:00 scripts/idiap/eval/sample_eval_shortcut_removal.sh
sbatch -p gpu -A balm --time=0-12:00:00 scripts/idiap/eval/sample_eval_ctr_reg.sh
sbatch -p gpu -A balm scripts/idiap/eval/validation_nelbo_split.sh
```

## `random_perturbation/`: random-token corruption probe

These scripts run `experiments/random_perturbation.py`, which corrupts a
fraction p of the tokens of real text and measures how well the model
restores them. The reports go to `results/random_perturbation/`; their file
names are listed in
[results/README.md](../../results/README.md#random_perturbation).

| Script | Models | Data and p |
|---|---|---|
| `duo17b_nelbo_vs_ctr_reg.sh` | DUO-17B (`best.ckpt`), CTR-Reg | OWT, p = 0.1 ... 0.5 |
| `duo17b_nelbo_vs_ctr_reg_datasets.sh` | DUO-17B (`best.ckpt`), CTR-Reg | WikiText-103, PubMed, LM1B, arXiv, AG News; p = 0.1 ... 0.4 |
| `duo17b_ctr_reg_lambda0.1.sh` | CTR-Reg λ = 0.1 | OWT and the five datasets above; p = 0.1 ... 0.4 |
| `duo17b_ctr_reg_time_independent.sh` | CTR-Reg time-independent | as above |
| `duo524b.sh` | DUO-524B | as above |
| `duo524b_ft_ctr_reg.sh` | DUO-524B-FT, checkpoint `0-6000`, 512-token chunks | as above |

`../eval_rebuttal/random_perturbation_duo524b_ft_ctr_reg.sh` repeats the last
row with checkpoint `2-24000` and 1024-token chunks. It writes to the same
files.

## `greedy_tail/`: greedy-tail ablation

For each g in 0 1 2 3 4 5 6 8 10 12 14 16 18 20, the sampler runs
`sampling.steps = 512 - g` steps and then g greedy (argmax) steps
(`sampling.noise_removal=greedy +sampling.noise_removal_steps=g`). Each run
writes Gen PPL, entropy and the samples to `results/greedy_tail/`.

| Script | Model | Samples |
|---|---|---|
| `duo17b_nelbo.sh` | DUO-17B | 128 x 8 |
| `duo17b_ctr_reg.sh` | CTR-Reg | 128 x 8 |
| `duo17b_ctr_reg_lambda0.1.sh` | CTR-Reg λ = 0.1 | 40 x 8 |
| `duo17b_ctr_reg_time_independent.sh` | CTR-Reg time-independent | 128 x 8 |
| `duo524b.sh` | DUO-524B | 40 x 8 |
| `mauve_samples.sh` | DUO-17B and CTR-Reg, g = 0 and 9 only, into `results/greedy_tail_mauve/` (scored with `analysis/compute_mauve.py`) | 625 x 8 = 5000 |

## `step_ablation/`: number of sampling steps

Total budgets of T = 16, 32, ..., 1024 steps, of which the last g are greedy
(the sampler runs T - g steps). Gen PPL and entropy are printed to the slurm
log; the samples are saved in the Hydra run directory under `outputs/`.

| Script | Models and greedy steps g |
|---|---|
| `duo17b_ctr_reg_greedy3.sh` | CTR-Reg, g = 3 (the T = 16 row runs 11 sampler steps, so 14 in total) |
| `duo17b_nelbo_vs_ctr_reg_greedy3.sh` | DUO-17B and CTR-Reg, g = 3 |
| `duo17b_greedy1_vs_greedy5.sh` | DUO-17B and CTR-Reg, g = 1 and g = 5 |
| `duo524b_ft_ctr_reg.sh` | DUO-524B-FT, g = 5, currently T = 512 only; env vars `CKPT`, `GREEDY`, `OUT`; samples to `outputs/step_ablation/540B_ft/` |

## `eval_rebuttal/`: rebuttal experiments

| Script | What it does |
|---|---|
| `nucleus_sweep.sh` | top-p sweep (p = 0.6 ... 1.0) for CTR-Reg (g = 10) and DUO-17B (g = 1), T = 512, into `results/nucleus_sampling/`. Run it with `bash` on a GPU node. `SMOKE=1` runs a short test into `results/nucleus_sampling_smoke/`. |
| `eval_gsm8k.sh` | GSM8K test accuracy (S-FLM protocol) of any set of checkpoints, plus a summary with exact McNemar p. Options include `--ckpt`, `--steps`, `--temps`, `--greedy`, `--sampler ancestral\|confidence\|renoise` and `--summary-only`; see the script header. The defaults fit an RTX 3090. |
| `eval_ft_tinygsm.sh` | older H100 version of `eval_gsm8k.sh` (samplers `ancestral` and `confidence` only, default steps 64 and 256) |
| `submit_gsm8k_grid.sh` | submits the GSM8K step sweep as one job per checkpoint, sampler, temperature and step group, and skips settings that already have results |
| `run_tinygsm_probe.sh` | runs `experiments/tinygsm_probe.py`, the random-token corruption probe on TinyGSM, for the λ = 0 and λ = 0.02 fine-tunes, then a paired comparison |
| `random_perturbation_duo524b_ft_ctr_reg.sh` | see `random_perturbation/` above |

[`eval_rebuttal/README.md`](eval_rebuttal/README.md) holds the exact
commands that were run (Sudoku seeds, GSM8K grids).

## `train/`: training, TinyGSM and Sudoku

| Script | What it trains or evaluates |
|---|---|
| `train_duo524_continue.sh` | continues DUO-524B on OWT with CTR-Reg (λ = 0.02, time power 1, threshold 0.5) at length 1024 on 1 H100, 34k steps (17.8B tokens); requeues itself before the time limit |
| `train_duo524_continue_rtx_3090.sh` | the same recipe with DDP over 4 (or 8) RTX 3090s; env vars `LAMBDA`, `RUN_NAME`, `MAX_STEPS`, ... DUO-524B-FT is `RUN_NAME=duo-ft-owt-ctr0.02-len1024-3090-v2` |
| `train_mdlm_owt_h100.sh` | MDLM from scratch on OWT at length 512 (17.8B tokens), 1 H100 |
| `train_tinygsm.sh` | DUO on TinyGSM with S-FLM's recipe on 1 GPU; env vars `LAMBDA`, `MAX_STEPS`, `FINETUNE` |
| `train_tinygsm_rtx_3090.sh` | the same with DDP over RTX 3090s |
| `train_tinygsm_scratch_h100.sh` | DUO + CTR-Reg (λ = 0.02) from scratch on TinyGSM, 2 H100s, 250k steps |
| `eval_tinygsm.sh` | GSM8K accuracy of the TinyGSM checkpoints (optional greedy tail), with a `summary.tsv` that pairs each CTR-Reg checkpoint with its control |
| `eval_tinygsm_conf.sh` | `eval_tinygsm.sh` plus `SAMPLER=confidence` (LLaDA-style low-confidence re-noising) |
| `eval_tinygsm_scratch.sh` | GSM8K accuracy of the from-scratch CTR-Reg checkpoint |
| `run_sudoku.sh` | Sudoku (S-FLM setup), NELBO only vs NELBO + CTR-Reg: generates the puzzles, trains, evaluates and writes summary tables; see the header for options |
| `run_sudoku_go.sh` | runs `run_sudoku.sh` for seeds 1-4 in the background, from an interactive GPU session; the log goes to `logs/sudoku/` |

[`train/README.md`](train/README.md) holds the exact commands that were run.
