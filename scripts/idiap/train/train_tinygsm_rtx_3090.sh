#!/usr/bin/env bash
#SBATCH --job-name=duo-tinygsm-3090
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:rtx3090:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --partition=gpu
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm_train/%x-%j.out
#SBATCH --error=logs/slurm_train/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# DUO on TinyGSM (S-FLM recipe: duo_base, SmolLM-135M tokenizer, length 512, global batch 512), DDP over RTX 3090s.
# Same optimisation as the 1xH100 script: 4 GPUs x 8 seqs x 16 accumulation = 512 seqs/step (8 GPUs: x 8, 2 GPUs: x 32).
# Validation on the same 32k sequences every 10k steps; milestones every 6000 steps; last.ckpt every 500 steps (for requeue).
# 30k fine-tune steps take ~22-24 h on 4 GPUs; if the 24 h limit is hit, the job requeues itself and resumes from last.ckpt.
# Needs the map_location / fast-forward lines in main.py and the rank-0 cache guard in tinygsm.py.
# Submit from the repo root, both lambdas on the same layout:
#   LAMBDA=0.02 MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -A balm scripts/idiap/train/train_tinygsm_rtx_3090.sh
#   LAMBDA=0.0  MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -A balm scripts/idiap/train/train_tinygsm_rtx_3090.sh

set -e
mkdir -p logs/slurm_train
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1  # GeForce cards have no usable PCIe peer-to-peer; avoids NCCL hangs on some consumer-GPU nodes
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

LAMBDA=${LAMBDA:-0.0}; MAX_STEPS=${MAX_STEPS:-250000}; FINETUNE=${FINETUNE:-}; LAST_EVERY=${LAST_EVERY:-500}
NGPU=${SLURM_NTASKS_PER_NODE:-4}; MB=8; ACC=$((512 / (NGPU * MB))); EB=${EB:-8}; VB=$((32000 / (EB * NGPU)))  # validation: 8 seqs/GPU (16 runs out of memory on 24 GB), same 32k seqs
[ $((NGPU * MB * ACC)) -eq 512 ] || { echo "512 seqs/step can't be split evenly over ${NGPU} GPUs: use 1, 2, 4 or 8"; exit 1; }
RUN_NAME=${RUN_NAME:-duo-tinygsm-ctr${LAMBDA}${FINETUNE:+-ft}-3090}
echo "Job ${SLURM_JOB_ID} on $(hostname) | restarts: ${SLURM_RESTART_COUNT:-0} | run: ${RUN_NAME} | ${NGPU} GPUs x ${MB} seqs x ${ACC} accum = 512 seqs/step"
echo "Time to finish from step 0, in hours = $((MAX_STEPS * ACC / 3600)) / (it/s shown in the progress bar)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

srun --kill-on-bad-exit=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=tiny-gsm model=small model.length=512 algo=duo_base \
    loader.global_batch_size=512 loader.batch_size=${MB} loader.eval_batch_size=${EB} trainer.accumulate_grad_batches=${ACC} loader.num_workers=4 \
    trainer.devices=${NGPU} trainer.num_nodes=1 trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=$((10000 * ACC)) trainer.limit_val_batches=${VB} trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=6000 callbacks.checkpoint_every_n_steps.save_top_k=-1 callbacks.checkpoint_every_n_steps.save_last=false \
    +callbacks.checkpoint_last._target_=lightning.pytorch.callbacks.ModelCheckpoint \
    '+callbacks.checkpoint_last.dirpath=${checkpointing.save_dir}/checkpoints' \
    +callbacks.checkpoint_last.every_n_train_steps=${LAST_EVERY} +callbacks.checkpoint_last.save_top_k=0 +callbacks.checkpoint_last.save_last=true \
    +algo.clean_conf_lambda=${LAMBDA} +algo.clean_conf_time_power=1.0 +algo.clean_conf_t_threshold=0.5 \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False \
    checkpointing.resume_from_ckpt=true ${FINETUNE:+training.finetune_path=${FINETUNE}} &
wait $!