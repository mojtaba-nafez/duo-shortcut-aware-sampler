#!/usr/bin/env bash
#SBATCH --job-name=duo-tinygsm-scratch-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH --output=logs-train-slurm/%x-%j.out
#SBATCH --error=logs-train-slurm/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# DUO + CTR-Reg from scratch on TinyGSM with S-FLM's DUO recipe (jdeschena/s-flm scripts/train/tinygsm/duo.sh):
#   duo_base, DiT small, SmolLM-135M tokenizer, length 512, loss on answer + pad, prompt kept clean,
#   global batch 512, 250k steps (65.5B token positions, ~11 epochs), Adam lr 3e-4, EMA 0.9999, bf16, seed 1.
# 2x H100: 64 seqs/GPU x 4 accumulation = 512 seqs/step. ~87 h of training, run as 8 h chunks (gpu_8h QOS: up to 6 H100 per user,
#   no cluster-wide H100 cap). 5 min before each 8 h limit the job requeues itself and resumes from last.ckpt (saved every 500 steps).
# Keep this GPU layout for the whole run: last.ckpt stores each GPU's position in the data.
# Validation every 10k steps on 32k held-out problems; milestones every 50k steps (5 files).
# Submit from the repo root:   sbatch -p gpu -A balm slurm_scripts/idiap/train/train_tinygsm_scratch_h100.sh      (lambda = 0.02)

set -e
ulimit -c 0  # no core dumps: after an NCCL abort the processes must exit at once (the first run sat idle for 7 h instead)
mkdir -p logs-train-slurm
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
trap 'echo "USR1 received: requeueing ${SLURM_JOB_ID}"; scontrol requeue ${SLURM_JOB_ID}' USR1

LAMBDA=${LAMBDA:-0.02}; MAX_STEPS=${MAX_STEPS:-250000}; SAVE_EVERY=${SAVE_EVERY:-50000}; LAST_EVERY=${LAST_EVERY:-500}
NGPU=${SLURM_NTASKS_PER_NODE:-2}; MB=${MB:-64}; ACC=$((512 / (NGPU * MB))); EB=$((64 / NGPU))
[ $((NGPU * MB * ACC)) -eq 512 ] || { echo "512 seqs/step can't be split evenly over ${NGPU} GPUs x ${MB}: use 1, 2, 4 or 8 GPUs"; exit 1; }
RUN_NAME=${RUN_NAME:-duo-tinygsm-ctr${LAMBDA}-scratch-h100}
echo "Job ${SLURM_JOB_ID} on $(hostname) | restarts: ${SLURM_RESTART_COUNT:-0} | run: ${RUN_NAME} | ${NGPU} GPUs x ${MB} seqs x ${ACC} accum = 512 seqs/step"
echo "Time to finish from step 0, in hours = $((MAX_STEPS * ACC / 3600)) / (it/s shown in the progress bar)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# NCCL self-test (~30 s): the first run hung forever at its first GPU-to-GPU transfer. Try direct GPU links, then host shared
# memory, then sockets; the working setting is exported to the training run.
T=${TMPDIR:-/tmp}/nccl_test_${SLURM_JOB_ID}.py; cat > ${T} <<'EOF'
import os, time, datetime, torch, torch.distributed as dist
r, w = int(os.environ['SLURM_PROCID']), int(os.environ['SLURM_NTASKS']); torch.cuda.set_device(int(os.environ['SLURM_LOCALID']))
dist.init_process_group('nccl', init_method=f"tcp://127.0.0.1:{os.environ['TEST_PORT']}", rank=r, world_size=w, timeout=datetime.timedelta(seconds=60))
x = torch.ones(2 ** 26, device='cuda'); dist.all_reduce(x); torch.cuda.synchronize(); t = time.time()
for _ in range(5): dist.all_reduce(x)
torch.cuda.synchronize(); ok = x[0].item() == w ** 6
if r == 0: print(f"NCCL all-reduce {'OK' if ok else 'WRONG RESULT'}: {5 * 2 ** 28 / (time.time() - t) / 1e9:.1f} GB/s", flush=True)
dist.destroy_process_group(); raise SystemExit(0 if ok else 1)
EOF
nccl_test() { TEST_PORT=$((20000 + SLURM_JOB_ID % 5000 + RANDOM % 1000)) timeout -k 10 150 srun --kill-on-bad-exit=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} python -u ${T}; }
nccl_test || { echo "NCCL: direct GPU links fail, retrying via host shared memory"; export NCCL_P2P_DISABLE=1 NCCL_NVLS_ENABLE=0; nccl_test; } \
  || { echo "NCCL: shared memory fails too, retrying via sockets"; export NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo; nccl_test; } \
  || { echo "NCCL does not work on $(hostname): resubmit with --exclude=$(hostname)"; exit 1; }

srun --kill-on-bad-exit=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} python -u -m main \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/${RUN_NAME} wandb.name=${RUN_NAME} \
    data=tiny-gsm model=small model.length=512 algo=duo_base \
    loader.global_batch_size=512 loader.batch_size=${MB} loader.eval_batch_size=${EB} trainer.accumulate_grad_batches=${ACC} loader.num_workers=6 \
    trainer.devices=${NGPU} trainer.num_nodes=1 trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=$((10000 * ACC)) trainer.limit_val_batches=500 trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=${SAVE_EVERY} callbacks.checkpoint_every_n_steps.save_top_k=-1 callbacks.checkpoint_every_n_steps.save_last=false \
    +callbacks.checkpoint_last._target_=lightning.pytorch.callbacks.ModelCheckpoint \
    '+callbacks.checkpoint_last.dirpath=${checkpointing.save_dir}/checkpoints' \
    +callbacks.checkpoint_last.every_n_train_steps=${LAST_EVERY} +callbacks.checkpoint_last.save_top_k=0 +callbacks.checkpoint_last.save_last=true \
    +algo.clean_conf_lambda=${LAMBDA} +algo.clean_conf_time_power=1.0 +algo.clean_conf_t_threshold=0.5 \
    +shortcut_removal=False +latent_noise=False eval.generate_samples=False \
    checkpointing.resume_from_ckpt=true &
wait $!