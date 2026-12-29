#!/usr/bin/env bash
#SBATCH --job-name=duo-ft-ctr-len1024
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=2-12:00:00
#SBATCH --output=logs/slurm_train/%x-%j.out
#SBATCH --error=logs/slurm_train/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# Budget: 512 seqs x 1024 tokens = 524,288 tokens/step; 34,000 steps = 17.8B tokens (same as the CSCS 512-ctx run).
# Restarts resume from <run dir>/checkpoints/last.ckpt; the first launch loads duo.ckpt via training.finetune_path.

set -e
mkdir -p logs/slurm_train

module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo

export PYTHONUNBUFFERED=1
echo "Job ${SLURM_JOB_ID} on $(hostname) | restart count: ${SLURM_RESTART_COUNT:-0} | python: $(which python) | CPUs: $(nproc)"

# 5 min before the time limit Slurm sends USR1 to this shell -> requeue the job (same job id, same script)
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

RUN_NAME=duo-ft-owt-ctr-0-02-len1024


python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=openwebtext-split model=small algo=duo model.length=1024 \
    loader.batch_size=32 loader.eval_batch_size=32 trainer.accumulate_grad_batches=16 loader.num_workers=8 \
    trainer.devices=1 trainer.num_nodes=1 trainer.max_steps=34000 \
    trainer.val_check_interval=96000 trainer.limit_val_batches=500 trainer.num_sanity_val_steps=0 \
    algo.curriculum.start=0 algo.curriculum.end=-1 \
    +algo.clean_conf_lambda=0.02 +algo.clean_conf_time_power=1.0 +algo.clean_conf_t_threshold=0.5 \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False \
    checkpointing.resume_from_ckpt=true training.finetune_path=/idiap/temp/mnafez/research/duo/weights/duo.ckpt &
wait $!


# python -u -m main \
#     hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/duo-ft-owt-ctr-0-02-len1024 \
#     loader.batch_size=32 \
#     loader.eval_batch_size=32 \
#     data=openwebtext-split \
#     wandb.name=duo-ft-owt-ctr-0-02-len1024-r1 \
#     model=small \
#     algo=duo \
#     model.length=1024 \
#     +shortcut_removal=False \
#     +latent_noise=False \
#     checkpointing.resume_from_ckpt=true \
#     loader.num_workers=16 \
#     trainer.devices=1 \
#     trainer.num_nodes=1 \
#     trainer.accumulate_grad_batches=16 \
#     +algo.clean_conf_lambda=0.02 \
#     +algo.clean_conf_time_power=1.0 \
#     +algo.clean_conf_t_threshold=0.5 \
#     trainer.val_check_interval=96000 \
#     trainer.limit_val_batches=1000 \
#     trainer.max_steps=68000 \
#     training.finetune_path=/idiap/temp/mnafez/research/duo/weights/duo.ckpt \
#     trainer.num_sanity_val_steps=0 \
#     eval.generate_samples=False \
#     algo.curriculum.start=0 \
#     algo.curriculum.end=-1 \