#!/usr/bin/env bash
#SBATCH --job-name=duo-ft-owt-3090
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

# DUO fine-tune on OWT with CTR-Reg at length 1024, DDP over RTX 3090s. Same recipe and token budget as the 1xH100 script:
#   512 seqs x 1024 tokens = 524,288 tokens/step x 34,000 steps = 17.8B tokens; lr, warmup, EMA, clipping unchanged.
#   4 GPUs: 4 seqs/GPU x 32 accumulation (8 GPUs: x 16). 512 = 2^9, so the GPU count must be 1, 2, 4 or 8 (6 can't split it).
#   Validation on the same 16k sequences every 6000 steps; milestones at 6k,12k,...,30k; last.ckpt every 500 steps (for requeue).
#   ~2-2.5 days, run in 24 h chunks: 5 min before the limit the job requeues itself and resumes from last.ckpt.
# Needs the map_location / fast-forward lines in main.py (_train, finetune branch).
# Submit from the repo root:
#   sbatch scripts/idiap/train/train_duo524_continue_rtx_3090.sh                                   # lambda = 0.02
#   LAMBDA=0.0 sbatch scripts/idiap/train/train_duo524_continue_rtx_3090.sh                        # no-CTR control, same layout
#   sbatch --ntasks-per-node=8 --gres=gpu:rtx3090:8 scripts/idiap/train/train_duo524_continue_rtx_3090.sh    # 8 GPUs, ~half the time
#   smoke test (~10 min, then delete outputs/smoke-3090):
#   RUN_NAME=smoke-3090 MAX_STEPS=20 LAST_EVERY=10 sbatch --time=00:30:00 scripts/idiap/train/train_duo524_continue_rtx_3090.sh

set -e
mkdir -p logs/slurm_train
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1  # GeForce cards have no usable PCIe peer-to-peer; avoids NCCL hangs on some consumer-GPU nodes
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

LAMBDA=${LAMBDA:-0.02}; MAX_STEPS=${MAX_STEPS:-34000}; LAST_EVERY=${LAST_EVERY:-500}
NGPU=${SLURM_NTASKS_PER_NODE:-4}; MB=4; ACC=$((512 / (NGPU * MB))); EB=${EB:-4}; VB=$((16000 / (EB * NGPU)))  # validation: 4 seqs/GPU (8 runs out of memory on 24 GB), same 16k seqs
[ $((NGPU * MB * ACC)) -eq 512 ] || { echo "512 seqs/step can't be split evenly over ${NGPU} GPUs: use 1, 2, 4 or 8"; exit 1; }
RUN_NAME=${RUN_NAME:-duo-ft-owt-ctr${LAMBDA}-len1024-3090}
echo "Job ${SLURM_JOB_ID} on $(hostname) | restarts: ${SLURM_RESTART_COUNT:-0} | run: ${RUN_NAME} | ${NGPU} GPUs x ${MB} seqs x ${ACC} accum = 512 seqs/step"
echo "Time to finish from step 0, in hours = $((MAX_STEPS * ACC / 3600)) / (it/s shown in the progress bar)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

srun --kill-on-bad-exit=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=openwebtext-split model=small algo=duo model.length=1024 \
    loader.batch_size=${MB} loader.eval_batch_size=${EB} trainer.accumulate_grad_batches=${ACC} loader.num_workers=4 \
    trainer.devices=${NGPU} trainer.num_nodes=1 trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=$((6000 * ACC)) trainer.limit_val_batches=${VB} trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=6000 callbacks.checkpoint_every_n_steps.save_last=false \
    +callbacks.checkpoint_last._target_=lightning.pytorch.callbacks.ModelCheckpoint \
    '+callbacks.checkpoint_last.dirpath=${checkpointing.save_dir}/checkpoints' \
    +callbacks.checkpoint_last.every_n_train_steps=${LAST_EVERY} +callbacks.checkpoint_last.save_top_k=0 +callbacks.checkpoint_last.save_last=true \
    algo.curriculum.start=0 algo.curriculum.end=-1 \
    +algo.clean_conf_lambda=${LAMBDA} +algo.clean_conf_time_power=1.0 +algo.clean_conf_t_threshold=0.5 \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False \
    checkpointing.resume_from_ckpt=true training.finetune_path=/idiap/temp/mnafez/research/duo/weights/duo.ckpt &
wait $!