#!/usr/bin/env bash
#SBATCH --job-name=duo-gsm8k-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --time=0-12:00:00
#SBATCH --output=logs-train-slurm/%x-%j.out
#SBATCH --error=logs-train-slurm/%x-%j.err

# GSM8K test accuracy (1319 problems), S-FLM protocol (arXiv 2605.11125): prompt clamped, generated program executed by
# sandbox_gsm8k.py, exact match with the gold answer. Paper targets for Duo (1024 steps): 17.2% at T=1, 36.0% at T=0.1.
# Runs every checkpoint in CKPTS in order (S-FLM's released Duo first; missing checkpoints are skipped), for every temperature in TEMPS.
# GREEDY=g adds g greedy-tail steps (CTR-Reg paper, Eq. 7) after the ancestral sampler and scores the output after every step
# k=0..g on the same samples (k=0 == the plain S-FLM run; NFE = steps + k).
# Results: ${ROOT}/<name>/T<temp>[_greedy<g>]/gsm8k_steps<n>_T<temp>[_greedy<k>].json and ${ROOT}/summary.tsv, which pairs each
# CTR-Reg checkpoint with its NELBO-only control (PAIRS) on the same problems: accuracy difference + exact McNemar p.
#   sbatch slurm_scripts/idiap/train/eval_tinygsm.sh                     (submit from the repo root)
#   optional env vars: STEPS='[32,128,1024]' TEMPS='1.0 0.1' GREEDY=10 ROOT=/some/dir CKPTS='name=/path/a.ckpt name2=/path/b.ckpt'
#                      PAIRS='treated:control ...' (defaults to the two lambda=0.02 vs lambda=0 fine-tunes at matched steps)
#   SAMPLER=confidence: LLaDA-style low-confidence re-noising instead of ancestral sampling (use TEMPS='0.0' for argmax);
#   REVISE=1 lets the model revise accepted tokens (retention left to the model), REVISE=0 freezes them.
#   Results then go to ${R}/outputs/gsm8k_eval_confidence-{revise,freeze}, so the ancestral tables stay separate.

set -e
mkdir -p logs-train-slurm
module load cuda/12.8.0
source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo
export PYTHONUNBUFFERED=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

R=/idiap/temp/mnafez/research/duo; F=${R}/outputs/duo-tinygsm-ctr
# CKPTS=${CKPTS:-"sflm-duo=${R}/weights/tinygsm/duo_nohp.ckpt ctr0.0-ft-30k=${F}0.0-ft-3090/checkpoints/1-30000.ckpt ctr0.02-ft-30k=${F}0.02-ft-3090/checkpoints/1-30000.ckpt"}
CKPTS=${CKPTS:-"ctr0.0-ft-30k=${F}0.0-ft-3090/checkpoints/1-30000.ckpt ctr0.02-ft-30k=${F}0.02-ft-3090/checkpoints/1-30000.ckpt"}
SAMPLER=${SAMPLER:-ancestral}; REVISE=${REVISE:-1}; RV=$( (( REVISE )) && echo revise || echo freeze ); SDIR=""; if [ "${SAMPLER}" != ancestral ]; then SDIR=_${SAMPLER}-${RV}; fi
STEPS=${STEPS:-[32,128,1024]}; TEMPS=${TEMPS:-1.0 0.1}; GREEDY=${GREEDY:-0}; ROOT=${ROOT:-${R}/outputs/gsm8k_eval${SDIR}}; PAIRS=${PAIRS:-ctr0.02-ft:ctr0.0-ft ctr0.02-ft-30k:ctr0.0-ft-30k}
LAST=$(echo "${STEPS}" | tr -d '[] ' | awk -F, '{print $NF}'); SUF=""; if (( GREEDY > 0 )); then SUF=_greedy${GREEDY}; fi

for TEMP in ${TEMPS}; do for ENTRY in ${CKPTS}; do
  NAME=${ENTRY%%=*}; CKPT=${ENTRY#*=}; OUT=${ROOT}/${NAME}/T${TEMP}${SUF}
  [ -f "${CKPT}" ] || { echo "MISSING ${CKPT}, skipping ${NAME}"; continue; }
  [ -f "${OUT}/gsm8k_steps${LAST}_T${TEMP}${SUF}.json" ] && { echo "DONE already: ${OUT}"; continue; }
  echo "=== ${NAME} ${SAMPLER}${SDIR:+ (${RV})} T=${TEMP} steps=${STEPS} greedy=${GREEDY} -> ${OUT}"
  python -u -m main mode=gsm8k_eval eval.checkpoint_path="${CKPT}" hydra.run.dir="${OUT}" gsm8k.output_dir="${OUT}" "gsm8k.steps=${STEPS}" gsm8k.temperature=${TEMP} ++gsm8k.greedy_steps=${GREEDY} ++gsm8k.sampler=${SAMPLER} ++gsm8k.revise=$( (( REVISE )) && echo true || echo false ) \
    data=tiny-gsm model=small model.length=512 algo=duo_base +shortcut_removal=False +latent_noise=False || echo "FAILED ${NAME} T=${TEMP}"
done; done

python - "${ROOT}" "${PAIRS}" <<'EOF'
import glob, json, math, os, sys
root, ctl, D = sys.argv[1], dict(p.split(':') for p in sys.argv[2].split()), {}
for f in sorted(glob.glob(f'{root}/*/T*/gsm8k_steps*.json')): d = json.load(open(f)); D.setdefault((os.path.relpath(f, root).split(os.sep)[0], d['temperature'], d['steps'], d.get('greedy_steps', 0)), d)
def cmp(a, b):  # b vs a on the same problems: accuracy difference in points (+won/-lost) and exact two-sided McNemar p
  x, y = [r['correct'] for r in a['records']], [r['correct'] for r in b['records']]; lo, hi = sum(u and not v for u, v in zip(x, y)), sum(v and not u for u, v in zip(x, y)); n = lo + hi
  return f"{100 * (hi - lo) / len(x):+.2f} (+{hi}/-{lo}, p={1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lo, hi) + 1)) / 2 ** n):.3f})"
rows = ['name\tT\tsteps\tgreedy\tacc(%)\tcorrect\tchanged@last_greedy_step\tvs_control\tvs_greedy0\n']
for (n, t, s, k), d in sorted(D.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0])):
  c, z, ch = D.get((ctl.get(n), t, s, k)), D.get((n, t, s, 0)), d.get('changed_per_greedy_step') or []
  rows.append(f"{n}\t{t}\t{s}\t{k}\t{100 * d['accuracy']:.2f}\t{d['num_correct']}/{d['num_total']}\t{f'{ch[-1]:.1f}' if ch else ''}\t{f'{cmp(c, d)} vs {ctl[n]}' if c else ''}\t{cmp(z, d) if z and k else ''}\n")
txt = ''.join(rows); print(txt); open(f'{root}/summary.tsv', 'w').write(txt)
EOF