#!/usr/bin/env bash
#SBATCH --job-name=duo-gsm8k-eval-scratch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/slurm_train/%x-%j.out
#SBATCH --error=logs/slurm_train/%x-%j.err

# Standalone GSM8K eval (1319 problems, S-FLM protocol) of the from-scratch CTR-Reg checkpoint (lambda=0.02, 50k steps):
# STEPS ancestral steps + GREEDY greedy-tail steps, output scored after every greedy step k=0..GREEDY, for each T in TEMPS.
# Results: ${OUT_ROOT}/T<temp>_greedy<g>/gsm8k_steps<n>_T<temp>[_greedy<k>].json, plus a table at the end (summary.tsv).
#   bash scripts/idiap/train/eval_tinygsm_scratch.sh     or     sbatch scripts/idiap/train/eval_tinygsm_scratch.sh   (from the repo root)
#   optional env vars: CKPT=/path.ckpt STEPS='[1024]' GREEDY=10 TEMPS='1.0 0.1' OUT_ROOT=/some/dir
#   CTRL=name=/path.ckpt (the name=path form of CKPTS in eval_tinygsm.sh) is shorthand for CKPT=/path.ckpt OUT_ROOT=outputs/gsm8k_eval/name;
#   a CKPT or OUT_ROOT that is set as well takes precedence.

set -e
mkdir -p logs/slurm_train
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

R=/idiap/temp/mnafez/research/duo
if [ -n "${CTRL}" ]; then  # CTRL=name=/path.ckpt, see the header
  [[ "${CTRL}" == ?*=?* ]] || { echo "CTRL must be name=/path.ckpt, got: ${CTRL}"; exit 1; }
  CKPT=${CKPT:-${CTRL#*=}}; OUT_ROOT=${OUT_ROOT:-${R}/outputs/gsm8k_eval/${CTRL%%=*}}
fi
CKPT=${CKPT:-${R}/outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/2-50000.ckpt}; STEPS=${STEPS:-[128]}; GREEDY=${GREEDY:-10}; TEMPS=${TEMPS:-1.0 0.1}
OUT_ROOT=${OUT_ROOT:-${R}/outputs/gsm8k_eval/ctr0.02-scratch-50k}; LAST=$(echo "${STEPS}" | tr -d '[] ' | awk -F, '{print $NF}'); SUF=""; if (( GREEDY > 0 )); then SUF=_greedy${GREEDY}; fi
[ -f "${CKPT}" ] || { echo "MISSING ${CKPT}"; exit 1; }

for TEMP in ${TEMPS}; do
  OUT=${OUT_ROOT}/T${TEMP}${SUF}
  [ -f "${OUT}/gsm8k_steps${LAST}_T${TEMP}${SUF}.json" ] && { echo "DONE already: ${OUT}"; continue; }
  echo "=== ${CKPT} T=${TEMP} steps=${STEPS} greedy=${GREEDY} -> ${OUT}"
  python -u -m main mode=gsm8k_eval eval.checkpoint_path="${CKPT}" hydra.run.dir="${OUT}" gsm8k.output_dir="${OUT}" "gsm8k.steps=${STEPS}" gsm8k.temperature=${TEMP} ++gsm8k.greedy_steps=${GREEDY} \
    data=tiny-gsm model=small model.length=512 algo=duo_base +shortcut_removal=False +latent_noise=False || echo "FAILED T=${TEMP}"
done

python - "${OUT_ROOT}" <<'EOF'
import glob, json, math, sys
D = {(d['temperature'], d['steps'], d.get('greedy_steps', 0)): d for f in sorted(glob.glob(f'{sys.argv[1]}/T*/gsm8k_steps*.json')) for d in [json.load(open(f))]}
def cmp(a, b):  # b vs a on the same problems: accuracy difference in points (+won/-lost) and exact two-sided McNemar p
  x, y = [r['correct'] for r in a['records']], [r['correct'] for r in b['records']]; lo, hi = sum(u and not v for u, v in zip(x, y)), sum(v and not u for u, v in zip(x, y)); n = lo + hi
  return f"{100 * (hi - lo) / len(x):+.2f} (+{hi}/-{lo}, p={1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lo, hi) + 1)) / 2 ** n):.3f})"
rows = ['T\tsteps\tgreedy\tacc(%)\tcorrect\tchanged@last_greedy_step\tvs_greedy0\n']
for (t, s, k), d in sorted(D.items()):
  z, ch = D.get((t, s, 0)), d.get('changed_per_greedy_step') or []
  rows.append(f"{t}\t{s}\t{k}\t{100 * d['accuracy']:.2f}\t{d['num_correct']}/{d['num_total']}\t{f'{ch[-1]:.1f}' if ch else ''}\t{cmp(z, d) if z and k else ''}\n")
txt = ''.join(rows); print(txt); open(f'{sys.argv[1]}/summary.tsv', 'w').write(txt)
EOF