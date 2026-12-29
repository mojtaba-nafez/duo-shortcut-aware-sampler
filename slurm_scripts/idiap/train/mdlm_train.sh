#!/usr/bin/env bash
#SBATCH --job-name=mdlm-owt-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH --output=logs-train-slurm/%x-%j.out
#SBATCH --error=logs-train-slurm/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# MDLM from scratch on OWT at length 512, same setup as your 512-length DUO / CTR-Reg checkpoints:
#   512 seqs x 512 tokens x 68,000 steps = 17.8B tokens; lr 3e-4 (2500 warmup), EMA 0.9999, bf16, seed 1 (repo defaults).
# 1x H100: 64 seqs x 8 accumulation = 512 seqs/step, ~40-45 h, run as 8 h chunks (gpu_8h QOS, no cluster-wide H100 cap):
#   5 min before each limit the job requeues itself and resumes from last.ckpt (saved every 500 steps).
# Validation on 32k OWT sequences (32 x 1000) every 6000 steps; milestones at 12k, 24k, ..., 60k; last.ckpt at 68k.
# Submit from the repo root:   sbatch -p gpu -A balm slurm_scripts/idiap/train/train_mdlm_owt_h100.sh

set -e
ulimit -c 0  # a crashed process must exit at once instead of holding the GPU
mkdir -p logs-train-slurm
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

MAX_STEPS=${MAX_STEPS:-68000}; LAST_EVERY=${LAST_EVERY:-500}; MB=64; ACC=8; RUN_NAME=${RUN_NAME:-mdlm-owt-len512-17b}
echo "Job ${SLURM_JOB_ID} on $(hostname) | restarts: ${SLURM_RESTART_COUNT:-0} | run: ${RUN_NAME} | 1 GPU x ${MB} seqs x ${ACC} accum = 512 seqs/step"
echo "Time to finish from step 0, in hours = $((MAX_STEPS * ACC / 3600)) / (it/s shown in the progress bar)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=openwebtext-split model=small algo=mdlm model.length=512 sampling.predictor=ancestral_cache \
    loader.global_batch_size=512 loader.batch_size=${MB} loader.eval_batch_size=32 trainer.accumulate_grad_batches=${ACC} loader.num_workers=8 \
    trainer.devices=1 trainer.num_nodes=1 trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=$((6000 * ACC)) trainer.limit_val_batches=1000 trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=12000 callbacks.checkpoint_every_n_steps.save_top_k=-1 callbacks.checkpoint_every_n_steps.save_last=false \
    +callbacks.checkpoint_last._target_=lightning.pytorch.callbacks.ModelCheckpoint \
    '+callbacks.checkpoint_last.dirpath=${checkpointing.save_dir}/checkpoints' \
    +callbacks.checkpoint_last.every_n_train_steps=${LAST_EVERY} +callbacks.checkpoint_last.save_top_k=0 +callbacks.checkpoint_last.save_last=true \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False eval.compute_generative_perplexity=False \
    checkpointing.resume_from_ckpt=true &
wait $!