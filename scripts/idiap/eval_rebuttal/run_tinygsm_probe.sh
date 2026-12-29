#!/usr/bin/env bash
#SBATCH --job-name=tinygsm-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/slurm_train/%x-%j.out
#SBATCH --error=logs/slurm_train/%x-%j.err

# Random-token corruption probe on TinyGSM (experiments/tinygsm_probe.py) for the lambda=0 and lambda=0.02 fine-tunes, then a paired comparison.
# Two corruption settings: answer_pad = the Figure 1 protocol (answer, EOS and padding corrupted at rate p, time input = p);
# reasoning = only operators / right-hand-side names / new numbers corrupted, everything else intact (closest to the greedy-tail case).
# Metrics count answer tokens only. Results: ${OUT_ROOT}/<region>_t-<time>/{lam0,lam0.02}.{npz,json} and compare_lam0_vs_lam0.02.txt
#   bash /idiap/temp/mnafez/research/duo/scripts/idiap/eval_rebuttal/run_tinygsm_probe.sh      (or sbatch; works from any directory)
#   optional env vars: CKPTS='name=/path.ckpt name=/path.ckpt' (control first) REGIONS='answer_pad reasoning answer' TIME=matched|0.002 N=8192
set -e
R=/idiap/temp/mnafez/research/duo; cd ${R}; mkdir -p logs/slurm_train
module load cuda/12.8.0 2>/dev/null || true; source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh; conda activate duo
export PYTHONUNBUFFERED=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python -c "import torch, sys; sys.exit(0 if torch.cuda.device_count() else 'STOP: no GPU visible in this shell; start a GPU session or use sbatch')"
[ -f experiments/tinygsm_probe.py ] || { echo "STOP: put tinygsm_probe.py in ${R}/experiments"; exit 1; }
CK=${R}/outputs/duo-tinygsm-ctr; CKPTS=${CKPTS:-"lam0=${CK}0.0-ft-3090/checkpoints/last.ckpt lam0.02=${CK}0.02-ft-3090/checkpoints/last.ckpt"}
REGIONS=${REGIONS:-answer_pad reasoning}; TIME=${TIME:-matched}; N=${N:-8192}; OUT_ROOT=${OUT_ROOT:-${R}/outputs/tinygsm_probe}
A=$(echo ${CKPTS} | awk '{print $1}' | cut -d= -f1); B=$(echo ${CKPTS} | awk '{print $2}' | cut -d= -f1)
for REG in ${REGIONS}; do
  OUT=${OUT_ROOT}/${REG}_t-${TIME}
  for E in ${CKPTS}; do
    NAME=${E%%=*}; CKPT=${E#*=}
    [ -f ${OUT}/${NAME}.npz ] && { echo "DONE already: ${OUT}/${NAME}.npz"; continue; }
    echo "=== ${NAME} region=${REG} time=${TIME} -> ${OUT}"
    python -u experiments/tinygsm_probe.py data=tiny-gsm model=small model.length=512 algo=duo_base +shortcut_removal=False +latent_noise=False \
      eval.checkpoint_path=${CKPT} +probe.name=${NAME} +probe.out=${OUT} +probe.region=${REG} +probe.time=${TIME} +probe.n=${N} hydra.run.dir=${OUT}/hydra/${NAME}
  done
  python experiments/tinygsm_probe.py --compare ${OUT} ${A} ${B}
done