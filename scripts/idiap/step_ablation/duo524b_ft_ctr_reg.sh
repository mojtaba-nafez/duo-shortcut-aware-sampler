#!/usr/bin/env bash
#SBATCH --job-name=540B-FT-step-ablation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=0-12:00:00
#SBATCH --output=results/random_perturbation/%x-%j.out
#SBATCH --error=results/random_perturbation/%x-%j.err

# Step ablation for a DUO checkpoint fine-tuned on OWT: unconditional samples (length 1024, 2 batches x 8) + gen-PPL (gpt2-large),
# with the last GREEDY steps used for greedy noise removal (total budget = STEP, so the sampler runs STEP-GREEDY steps).
#   sbatch scripts/idiap/step_ablation/duo524b_ft_ctr_reg.sh            optional env vars: CKPT=... GREEDY=5 OUT=...
# Submit from the repo root.

set -e
mkdir -p results/random_perturbation
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1
echo "Python: $(which python) | CUDA_HOME: $CUDA_HOME | NVCC: $(which nvcc)"

CKPT=${CKPT:-/idiap/temp/mnafez/research/duo/outputs/duo-ft-owt-ctr0.02-len1024-3090-v2/checkpoints/0-6000.ckpt}
# CKPT=${CKPT:-/idiap/temp/mnafez/research/duo/weights/duo.ckpt}
GREEDY=${GREEDY:-5}
OUT=${OUT:-$PWD/outputs/step_ablation/540B_ft}
# OUT=${OUT:-$PWD/outputs/step_ablation/540B}
mkdir -p "$OUT"

ARGS=(mode=sample_eval data=openwebtext-split algo=duo_base eval.checkpoint_path="$CKPT" +wandb.offline=true +shortcut_removal=False +latent_noise=False +use_trained_scaling_factor=False +activate_nvib_noise=False model.length=1024 loader.eval_batch_size=8 loader.batch_size=16 sampling.num_sample_batches=2 eval.gen_ppl_eval_model_name_or_path=gpt2-large sampling.noise_removal=greedy +sampling.noise_removal_steps=$GREEDY)

# for step in 8 16 32 64 128 256 512 1024; do
for step in 512; do
  final_step=$((step - GREEDY))
  echo "=== total $step | sampler $final_step | greedy $GREEDY ==="
  python main.py "${ARGS[@]}" sampling.steps=$final_step eval.generated_samples_path="$OUT/540B-original-greedy-${GREEDY}-steps${final_step}.json" || echo "!!! step $step failed, continuing"
done