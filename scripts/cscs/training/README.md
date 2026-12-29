# CSCS training scripts (the 17B runs)

Training scripts for the CSCS Clariden cluster (account `a0236`, partition
`normal`). They train the 17B-token DUO models that the Idiap scripts
evaluate. Every run uses the same setup:

- `algo=duo`, `model=small` (DiT), OpenWebText (`data=openwebtext-split`),
  length 512;
- 2 nodes x 4 GH200, 64 sequences per GPU, so 512 sequences per step;
- 68k steps, i.e. 512 x 512 x 68,000 = 17.8B tokens;
- validation every 6000 steps on 1000 batches.

The scripts run inside the `gidd` container environment, with the repo at
`/mnt/home/NLU/duo`. Their slurm logs go to `logs-train-slurm/` in the CSCS
checkout.

| Script | Model | Overrides | Checkpoint folder in `our-cscs-trained-checkpoints/` |
|---|---|---|---|
| `train_duo17b_nelbo.sh` | DUO-17B (NELBO only) | none | `our-pretrain-weights/duo-17B/` |
| `train_duo17b_nvib.sh` | NVIB blocks | `model.nvib_layers=[4,6,8]` | `our-pretrain-weights/duo-nvib-17B/` |
| `train_duo17b_shortcut_removal.sh` | shortcut removal | `+shortcut_removal=True` | `duo-sa-removal-17B/` |
| `train_duo17b_ctr_reg_lambda0.1.sh` | CTR-Reg, λ = 0.1 | `+algo.clean_conf_lambda=0.1` (time power and threshold not set; the code defaults are 0 and 0.7) | `duo-17B-clean-loss-term/` |
| `train_duo17b_ctr_reg_lambda0.1_time_dependent.sh` | CTR-Reg λ = 0.1 | λ = 0.1, time power 1, threshold 0.7 | `duo-17B-clean-loss-term-time-dependent/` |
| `train_duo17b_ctr_reg_lambda0.02_time_dependent.sh` | CTR-Reg (main run) | λ = 0.02, time power 1, threshold 0.5 | `duo-17B-clean-loss-term-time-dependent-0-02/` |
| `train_duo17b_ctr_reg_lambda0.02_time_independent.sh` | CTR-Reg time-independent | λ = 0.02, time power 0, threshold 1.0 | `duo-17B-clean-loss-term-time-independent-0-02-ablation/` |

The CTR-Reg overrides are `+algo.clean_conf_lambda`,
`+algo.clean_conf_time_power` and `+algo.clean_conf_t_threshold` (see the
main [README](../../../README.md#ctr-reg)). `duo-nvib-17-softplus-act/`, a
later NVIB run, has no script here.

## Submit

From the CSCS checkout:

```bash
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_nelbo.sh
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_nvib.sh
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_shortcut_removal.sh
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_ctr_reg_lambda0.1.sh
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_ctr_reg_lambda0.1_time_dependent.sh
sbatch --environment=gidd --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_ctr_reg_lambda0.02_time_dependent.sh
sbatch --nodes=2 -A a0236 --time=0-12:00:00 scripts/cscs/training/train_duo17b_ctr_reg_lambda0.02_time_independent.sh
```

A 10-minute test on the debug partition:

```bash
sbatch --nodes=2  -A a0236 --partition=debug --time=0-00:10:00 /users/mojtaba_nafez/NLU/duo/scripts/cscs/training/train_duo17b_ctr_reg_lambda0.02_time_independent.sh
```

The training output is not printed live: follow the run on wandb. The log
can look frozen after the first backward pass; rank 0 prints a line every
500 batches (`TrainerBase.training_step`).
