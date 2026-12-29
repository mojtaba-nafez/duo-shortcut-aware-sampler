#!/usr/bin/env bash
#SBATCH --job-name=duo-tinygsm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm_train/%x-%j.out
#SBATCH --error=logs/slurm_train/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# DUO on TinyGSM with S-FLM's recipe on 1 GPU: duo_base (no curriculum), SmolLM-135M tokenizer, length 512,
# global batch 512 = 64 x 8 accumulation, 250k steps, validation every 10k steps (= 80k micro-batches).
#   LAMBDA=0.0  sbatch scripts/idiap/train/train_tinygsm.sh    # baseline
#   LAMBDA=0.02 sbatch scripts/idiap/train/train_tinygsm.sh    # + CTR-Reg
# Cheaper variant: continue S-FLM's released TinyGSM DUO instead of training from scratch, e.g.
#   LAMBDA=0.02 MAX_STEPS=25000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/s-flm/tinygsm/duo.ckpt sbatch scripts/idiap/train/train_tinygsm.sh
# Submit from the repo root. The first launch tokenizes TinyGSM into data.cache_dir (once, takes a while on 8 CPUs).

set -e
mkdir -p logs/slurm_train
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

LAMBDA=${LAMBDA:-0.0}; MAX_STEPS=${MAX_STEPS:-250000}; FINETUNE=${FINETUNE:-}
RUN_NAME=duo-tinygsm-ctr${LAMBDA}${FINETUNE:+-ft}
echo "Job ${SLURM_JOB_ID} on $(hostname) | restarts: ${SLURM_RESTART_COUNT:-0} | run: ${RUN_NAME} | CPUs: $(nproc)"

python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=tiny-gsm model=small model.length=512 algo=duo_base \
    loader.global_batch_size=512 loader.batch_size=64 loader.eval_batch_size=64 trainer.accumulate_grad_batches=8 loader.num_workers=8 \
    trainer.devices=1 trainer.num_nodes=1 trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=80000 trainer.limit_val_batches=500 trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=6000 callbacks.checkpoint_every_n_steps.save_top_k=-1 \
    +algo.clean_conf_lambda=${LAMBDA} +algo.clean_conf_time_power=1.0 +algo.clean_conf_t_threshold=0.5 \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False \
    checkpointing.resume_from_ckpt=true ${FINETUNE:+training.finetune_path=${FINETUNE}} &
wait $!
