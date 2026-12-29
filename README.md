# DUO with CTR-Reg

This repo is a research fork of [DUO](https://github.com/s-sahoo/duo) ("The
Diffusion Duality", uniform-state discrete diffusion language models), which
builds on [MDLM](https://github.com/kuleshov-group/mdlm). The upstream README
is kept in [docs/upstream_README.md](docs/upstream_README.md).

The fork adds:

- **CTR-Reg**, a training regularizer on the model's confidence at clean
  tokens (see [CTR-Reg](#ctr-reg)), and the 17B-token OWT models trained with
  and without it;
- a **multi-step greedy tail** for sampling (`+sampling.noise_removal_steps`);
- a **validation NELBO split** into clean and corrupted positions
  (`+val_loss_save_path`);
- **TinyGSM training and GSM8K evaluation** (`tinygsm.py`,
  `mode=gsm8k_eval`) and **Sudoku** (`sudoku.py`, `sudoku_main.py`), both
  following [S-FLM](https://github.com/jdeschena/s-flm);
- architecture variants: **NVIB** blocks, **shortcut removal** and **latent
  noise** (see [Options](#options));
- the experiments in `experiments/` and the analysis tools in `analysis/`.

## Layout

```
main.py                 Hydra entry point: train, ppl_eval, sample_eval, fid_eval, gsm8k_eval
trainer_base.py         Lightning module shared by all algorithms (CTR-Reg, NELBO split and greedy tail live here)
algo.py                 algorithms: DUO, DUO_BASE, MDLM, SEDD, D3PM, AR, Distillation
dataloader.py           datasets and tokenizers
metrics.py              NLL / perplexity / Gen PPL / entropy
tinygsm.py              TinyGSM data and the GSM8K eval
sandbox_gsm8k.py        runs the generated GSM8K programs (verbatim from S-FLM)
sudoku.py               Sudoku data, tokenizer and eval
sudoku_main.py          entry point for Sudoku runs (main.py plus data=sudoku and mode=sudoku_eval)
discrete_diffusion_harness.py, utils.py   lm-eval-harness wrapper and logging (upstream)
models/                 DiT backbone (dit.py), NVIB blocks (nvib_block.py, nvib_layer.py), UNet, EMA
configs/                Hydra configs: algo/, data/, model/, noise/, ...
integral/               precomputed tables for DUO's curriculum (upstream)
experiments/            standalone experiments that import the codebase
analysis/               scripts that read results and print or save tables
scripts/upstream/       DUO's original scripts
scripts/idiap/          our runs on the Idiap cluster          -> scripts/idiap/README.md
scripts/cscs/training/  our 17B training runs on CSCS          -> scripts/cscs/training/README.md
docs/                   upstream README, Idiap and CSCS notes
results/                experiment results                     -> results/README.md
logs/                   slurm logs
outputs/                Hydra run directories and training checkpoints
weights/, our-cscs-trained-checkpoints/   checkpoints           -> Checkpoints below
data/                   dataset caches
text_clean.txt          a text file that other repos read from this path
```

`results/`, `logs/`, `outputs/`, `weights/`, `our-cscs-trained-checkpoints/`
and `data/` are not tracked by git. `rand_perturb_exp` is a link to
`results/random_perturbation`, kept because another repo writes to that path.

## Setup

```bash
conda create -n duo python=3.11
conda activate duo
conda install nvidia/label/cuda-12.4.0::cuda-toolkit
pip install -r requirements.txt
pip install flash_attn==2.7.4.post1
```

On Idiap the env already exists:
`source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh && conda activate duo`.
[docs/cscs.md](docs/cscs.md) covers the CSCS setup.

## Usage

Run everything from the repo root; the scripts use paths relative to it.
`main.py` takes Hydra overrides. Every run must set `+shortcut_removal` and
`+latent_noise`, because they have no default in `configs/config.yaml`:

```bash
# Unconditional samples + Gen PPL with a 10-step greedy tail (502 + 10 = 512 steps)
python main.py \
    mode=sample_eval \
    data=openwebtext-split \
    algo=duo_base \
    eval.checkpoint_path=/idiap/temp/mnafez/research/duo/our-cscs-trained-checkpoints/duo-17B-clean-loss-term-time-dependent-0-02/last.ckpt \
    sampling.steps=502 \
    +wandb.offline=true \
    +shortcut_removal=False \
    +latent_noise=False \
    model.length=512 \
    loader.eval_batch_size=8 \
    loader.batch_size=8 \
    sampling.num_sample_batches=128 \
    eval.gen_ppl_eval_model_name_or_path="gpt2-large" \
    sampling.noise_removal=greedy \
    +sampling.noise_removal_steps=10 \
    eval.generated_samples_path="$PWD/samples.json"
```

The scripts are the reference for every other run:

| Task | Where |
|---|---|
| train the 17B models (NELBO, CTR-Reg, NVIB, shortcut removal) | [scripts/cscs/training/](scripts/cscs/training/README.md) |
| fine-tune DUO-524B with CTR-Reg, train MDLM | [scripts/idiap/train/](scripts/idiap/README.md#train-training-tinygsm-and-sudoku) |
| sample quality, greedy tail, step and nucleus ablations | [scripts/idiap/](scripts/idiap/README.md) |
| validation NELBO split | `scripts/idiap/eval/validation_nelbo_split.sh` |
| TinyGSM training, GSM8K eval | `scripts/idiap/train/train_tinygsm*.sh`, `eval_tinygsm*.sh`, `scripts/idiap/eval_rebuttal/eval_gsm8k.sh` |
| Sudoku | `scripts/idiap/train/run_sudoku.sh` |
| upstream DUO / MDLM / SEDD / AR runs | [docs/upstream_README.md](docs/upstream_README.md), `scripts/upstream/` |

## CTR-Reg

`trainer_base.Diffusion._clean_confidence_loss` adds, during training only,

```
clean_conf_lambda * [t < clean_conf_t_threshold] * (1 - t) ** clean_conf_time_power * (-log p_theta(x0 | xt))
```

at every clean position (`xt == x0`) to the per-token loss. It reuses the
logits of the main loss, so it costs no extra forward pass.

| Option | Default | Meaning |
|---|---|---|
| `+algo.clean_conf_lambda` | 0.0 (off) | weight of the term |
| `+algo.clean_conf_time_power` | 0.0 | time weighting `(1 - t) ** power`; 0 = flat |
| `+algo.clean_conf_t_threshold` | 0.7 | only examples with `t < threshold` contribute; 1.0 = no gate |

The main CTR-Reg run uses λ = 0.02, power 1, threshold 0.5.

## Options

Options added by this fork, on top of the upstream config:

| Option | Read in | Effect |
|---|---|---|
| `+shortcut_removal=<bool>` (required) | `models/dit.py` | in blocks after block 6, no token attends to itself |
| `+latent_noise=<bool>` (required) | `models/dit.py` | adds Gaussian noise (2% of the hidden-state std) to the input of blocks 4-8 |
| `model.nvib_layers=[4,6,8]` | `models/dit.py` | replaces these blocks with NVIB blocks (`[]` by default) |
| `model.nvib_lambda_klg`, `model.nvib_lambda_kld` | `trainer_base.py` | weights of the NVIB Gaussian and Dirichlet KL terms |
| `+use_trained_scaling_factor=<bool>` | NVIB blocks | use the training-time alpha scaling (0.2) at inference instead of 0.04 |
| `+activate_nvib_noise=<bool>` | NVIB blocks | sample the NVIB latents at inference instead of using their means |
| `+algo.clean_conf_*` | `trainer_base.py` | CTR-Reg, see above |
| `sampling.noise_removal=greedy` + `+sampling.noise_removal_steps=<g>` | `trainer_base.py` | g greedy (argmax) steps after the sampler; 1 if not set, as upstream |
| `+val_loss_save_path=<prefix>` | `trainer_base.py` | each validation writes `<prefix>_<step>.{pt,json}`, the NELBO split into clean / corrupted and right / wrong positions, per noise level (default prefix `nelbo`) |
| `data.keep_prompt_clean` | `trainer_base.py` | never noise the prompt (TinyGSM, Sudoku) |
| `gsm8k.*` | `tinygsm.py` | settings of `mode=gsm8k_eval` (`configs/config.yaml`) |

## Checkpoints

| Model | Path |
|---|---|
| DUO-524B (official DUO, 1M steps x 512 x 1024 tokens) | `weights/duo.ckpt` |
| DUO distilled (official) | `weights/duo-distilled.ckpt` |
| S-FLM's TinyGSM DUO | `weights/tinygsm/duo.ckpt`, `duo_nohp.ckpt` (hyper-parameters stripped by `strip_ckpt_hparams.py`) |
| our 17B-token OWT runs (68k steps x 512 x 512 tokens) | `our-cscs-trained-checkpoints/<run>/{best,last}.ckpt`, one folder per script in [scripts/cscs/training/](scripts/cscs/training/README.md) |
| DUO-524B-FT (DUO-524B fine-tuned with CTR-Reg, length 1024) | `outputs/duo-ft-owt-ctr0.02-len1024-3090-v2/checkpoints/` |
| TinyGSM fine-tunes and from-scratch runs, Sudoku | `outputs/<run>/checkpoints/` |

[results/README.md](results/README.md) gives the short names used in the
results (DUO-17B, CTR-Reg, ...). The checkpoints store the tokenizer as a
pickled `dataloader.VocabSizeTokenizerWrapper` or `sudoku.SudokuTokenizer`,
so `dataloader.py` and `sudoku.py` must stay at the repo root.

## Experiments and analysis

| Script | What it does |
|---|---|
| `experiments/random_perturbation.py` | random-token corruption probe on a text corpus: denoising accuracy on the corrupted tokens, copy rate, clean-token accuracy |
| `experiments/greedy_tail_duo.py` | n ancestral steps, then up to g greedy steps, logging the positions changed at every step |
| `experiments/exposure_bias.py` | exposure-bias experiments (path audit, restarts) |
| `experiments/rr_sampler.py` | Retain-Revise sampler for CTR-Reg models |
| `experiments/tinygsm_probe.py` | the corruption probe on TinyGSM answers, broken down by token role |
| `analysis/compute_mauve.py` | MAUVE of generated samples against held-out OWT |
| `analysis/jsons_to_xlsx.py` | collects the NELBO-split reports into an Excel workbook |
| `analysis/report_greedy_tail.py` | LaTeX table and plot of the greedy-tail runs |
| `analysis/analyze_greedy.py` | greedy-tail diagnostics of the GSM8K eval outputs |
| `analysis/probe_compare.py` | retention / revision per noise level from the validation reports of training runs |
| `analysis/seed_table.py`, `analysis/sudoku_diag.py` | Sudoku accuracy across seeds, and diagnostics of the failed grids |

Each file's docstring gives its usage. The experiments take the same Hydra
overrides as `main.py`.

## Known issues

- The UNet backbone (CIFAR-10) and `algo.backbone=hf_dit` do not accept the
  extra forward arguments added to the DiT (shortcut removal, latent noise,
  NVIB), so these runs fail.
- `model=medium` has no `nvib_layers`, which the DiT reads.
- `algo=ot-finetune` refers to `algo.OptimalTransportFinetune`, which does
  not exist.
- `scripts/idiap/eval_rebuttal/eval_gsm8k.sh --late-pad` sets
  `gsm8k.late_pad`, which `tinygsm.py` does not read.

## Citation

This repo is built on DUO and MDLM. Cite DUO with:

```
@inproceedings{
    sahoo2025the,
    title={The Diffusion Duality},
    author={Subham Sekhar Sahoo and Justin Deschenaux and Aaron Gokaslan and Guanghan Wang and Justin T Chiu and Volodymyr Kuleshov},
    booktitle={Forty-second International Conference on Machine Learning},
    year={2025},
    url={https://openreview.net/forum?id=9P9Y8FOSOk}
}

@inproceedings{
    deschenaux2026the,
    title={The Diffusion Duality, Chapter {II}: \${\textbackslash}Psi\$-Samplers and Efficient Curriculum},
    author={Justin Deschenaux and Caglar Gulcehre and Subham Sekhar Sahoo},
    booktitle={The Fourteenth International Conference on Learning Representations},
    year={2026},
    url={https://openreview.net/forum?id=RSIoYWIzaP}
}
```
