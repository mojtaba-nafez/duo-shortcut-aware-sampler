# Training commands (Idiap)

The commands used to submit the scripts in this folder, grouped by run. Run
them from the repo root (`cd /idiap/temp/mnafez/research/duo`). Each
script's header lists its options, and [../README.md](../README.md#train-training-tinygsm-and-sudoku)
describes the scripts.

## DUO-524B fine-tune on OWT with CTR-Reg (length 1024)

On 1 H100:

```bash
sbatch -p gpu -A balm scripts/idiap/train/train_duo524_continue.sh
```

On RTX 3090s (DDP). This run is DUO-524B-FT:

```bash
RUN_NAME=duo-ft-owt-ctr0.02-len1024-3090-v2 sbatch -p gpu -A balm scripts/idiap/train/train_duo524_continue_rtx_3090.sh
```

## TinyGSM, S-FLM recipe, 1 GPU

From scratch:

```bash
LAMBDA=0.0  sbatch scripts/idiap/train/train_tinygsm.sh    # baseline
LAMBDA=0.02 sbatch scripts/idiap/train/train_tinygsm.sh    # + CTR-Reg
```

30k-step fine-tune of S-FLM's TinyGSM DUO checkpoint:

```bash
LAMBDA=0.02 MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -p gpu -A balm scripts/idiap/train/train_tinygsm.sh
LAMBDA=0.0  MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -p gpu -A balm scripts/idiap/train/train_tinygsm.sh
```

## TinyGSM fine-tune on RTX 3090s

```bash
for L in 0.02 0.0; do LAMBDA=$L MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo_nohp.ckpt \
  sbatch -p gpu -A balm --time=1-06:00:00 scripts/idiap/train/train_tinygsm_rtx_3090.sh; done
```

## TinyGSM from scratch with CTR-Reg, 2 H100s

```bash
sbatch -p gpu -A balm --qos=prio-salonika_unitable-4d --time=4-12:00:00 scripts/idiap/train/train_tinygsm_scratch_h100.sh
squeue -u $USER --start
```

GSM8K eval of its 50k-step checkpoint (the script's default).
`CTRL=name=/path.ckpt` picks the checkpoint and the results folder,
`outputs/gsm8k_eval/<name>/`:

```bash
CTRL=ctr0.02-scratch-50k=/idiap/temp/mnafez/research/duo/outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/2-50000.ckpt bash scripts/idiap/train/eval_tinygsm_scratch.sh
```
