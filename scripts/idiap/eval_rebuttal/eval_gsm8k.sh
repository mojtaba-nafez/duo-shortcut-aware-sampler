#!/usr/bin/env bash
#SBATCH --job-name=gsm8k-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --partition=gpu
#SBATCH --account=balm
#SBATCH --time=0-07:59:00
#SBATCH --output=/idiap/temp/mnafez/research/duo/logs/slurm_train/%x-%j.out
#SBATCH --error=/idiap/temp/mnafez/research/duo/logs/slurm_train/%x-%j.err
# GSM8K test accuracy (1319 problems, S-FLM protocol) for any set of checkpoints, plus a summary that compares them on the
# same problems (exact McNemar p). Every setting is an input; sbatch's own options (e.g. --time=12:00:00) go before the script.
# usage: [sbatch] eval_gsm8k.sh [options] [-- extra Hydra overrides for main.py]
#   --ckpt NAME=PATH  checkpoint to evaluate, repeatable (default: lam0 and lam0.02 = last.ckpt of the two TinyGSM fine-tunes)
#   --pair A:B        summary column "A - B", repeatable (default: every other checkpoint vs the first one)
#   --steps 32,128    sampling steps, comma-separated; all values run with one model load
#   --temps 1.0,0.1   sampling temperatures, comma-separated (0.0 = argmax)
#   --greedy 10       greedy-tail steps scored after the sampler; the plain file (no _greedy suffix) is the sampler alone
#   --sampler NAME    ancestral (default), confidence, or renoise (predict-and-renoise: the Simplex paper's PC baseline);
#                     --freeze makes the confidence sampler freeze accepted tokens
#   --summary-only    only write the summary tables from the results already in --out (no GPU needed)
#   --late-pad        confidence sampler: decide EOS/PAD last (results in <sampler>-latepad/); without it, trailing padding
#                     is decided first and fixes the answer length early
#   --seed K          sampling seed (default: the config's); each seed gets its own folder
#   --bs N            batch size (default 16, which fits a 24 GB RTX 3090; an H100 takes 64)
#   --out DIR         results root (default: <repo>/outputs/gsm8k); a run writes DIR/NAME/<sampler>[_seed<K>]/T<temp>/
#   --repo DIR        repo root (default: /idiap/temp/mnafez/research/duo)
#   --base "..."      model/data overrides (default: data=tiny-gsm model=small model.length=512 algo=duo_base ...)
# examples:
#   sbatch eval_gsm8k.sh
#   sbatch eval_gsm8k.sh --ckpt a=/path/a.ckpt --ckpt b=/path/b.ckpt --steps 1024 --temps 1.0 --seed 2
#   bash eval_gsm8k.sh --sampler confidence --temps 0.0 --greedy 0 -- gsm8k.timeout=10
set -e
CK=(); PAIRS=(); EXTRA=(); STEPS=32,128; TEMPS=1.0,0.1; GREEDY=10; SAMPLER=ancestral; REVISE=true; LATE=false; SUMONLY=0; SEED=; BS=16; OUT=; REPO=/idiap/temp/mnafez/research/duo
BASE='data=tiny-gsm model=small model.length=512 algo=duo_base +shortcut_removal=False +latent_noise=False'
while (($#)); do case $1 in
  --ckpt) CK+=("$2"); shift 2;; --pair) PAIRS+=("$2"); shift 2;; --steps) STEPS=$2; shift 2;; --temps) TEMPS=$2; shift 2;; --greedy) GREEDY=$2; shift 2;;
  --sampler) SAMPLER=$2; shift 2;; --freeze) REVISE=false; shift;; --late-pad) LATE=true; shift;; --summary-only) SUMONLY=1; shift;; --seed) SEED=$2; shift 2;; --bs) BS=$2; shift 2;; --out) OUT=$2; shift 2;;
  --repo) REPO=$2; shift 2;; --base) BASE=$2; shift 2;; --) shift; EXTRA=("$@"); break;; -h|--help) grep '^# ' "$0" | cut -c3-; exit 0;;
  *) echo "unknown argument: $1 (try --help)"; exit 1;;
esac; done
[[ $SAMPLER =~ ^(ancestral|confidence|renoise)$ ]] || { echo "--sampler must be ancestral, confidence or renoise"; exit 1; }; STEPS=${STEPS// /}; TEMPS=${TEMPS// /}
F=$REPO/outputs/duo-tinygsm-ctr; ((${#CK[@]})) || CK=(lam0=${F}0.0-ft-3090/checkpoints/last.ckpt lam0.02=${F}0.02-ft-3090/checkpoints/last.ckpt)
TAG=$SAMPLER; [ $SAMPLER = confidence ] && TAG+=-$([ $REVISE = true ] && echo revise || echo freeze)$([ $LATE = true ] && echo -latepad || true); [ -n "$SEED" ] && TAG+=_seed$SEED
OUT=$(realpath -m "${OUT:-$REPO/outputs/gsm8k}"); L=$( ((GREEDY > 0)) && echo _greedy$GREEDY || true )  # L: suffix of the last file a run writes
declare -A P STEP; NAMES=(); for C in "${CK[@]}"; do N=${C%%=*}; P[$N]=$(realpath -m "${C#*=}"); NAMES+=($N)
  [[ $C == *=* && -f ${P[$N]} ]] || { echo "bad --ckpt '$C' (need NAME=PATH to an existing file)"; exit 1; }; done
((${#PAIRS[@]})) || for N in "${NAMES[@]:1}"; do PAIRS+=($N:${NAMES[0]}); done

cd $REPO && mkdir -p $OUT
module load cuda/12.8.0; source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh; conda activate duo
export PYTHONUNBUFFERED=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
((SUMONLY)) || nvidia-smi -L >/dev/null 2>&1 || { echo 'No GPU visible: submit with sbatch, or run bash inside a GPU session'; exit 1; }
for N in "${NAMES[@]}"; do  # training step of each checkpoint, so you know whether a comparison is step-matched
  STEP[$N]=$(python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['global_step'])" ${P[$N]} 2>/dev/null || echo '?'); echo "$N: global_step ${STEP[$N]}  <- ${P[$N]}"; done
for AB in "${PAIRS[@]}"; do A=${AB%%:*} B=${AB#*:}; [ "${STEP[$A]:-?}" = "${STEP[$B]:-?}" ] && [ "${STEP[$A]:-?}" != '?' ] || echo "WARNING: $A and $B are at different (or unknown) training steps"; done

((SUMONLY)) || for T in ${TEMPS//,/ }; do for N in "${NAMES[@]}"; do D=$OUT/$N/$TAG/T$T
  TODO=$(for s in ${STEPS//,/ }; do [ -f $D/gsm8k_steps${s}_T$T$L.json ] || echo $s; done | paste -sd, -)  # only the step counts without results
  [ -n "$TODO" ] || { echo "DONE already: $D (steps $STEPS)"; continue; }
  echo "=== $N $TAG T=$T steps=[$TODO] greedy=$GREEDY -> $D"
  python -u -m main mode=gsm8k_eval ${SEED:+seed=$SEED} eval.checkpoint_path=${P[$N]} hydra.run.dir=$D/hydra_steps${TODO//,/-} gsm8k.output_dir=$D "gsm8k.steps=[$TODO]" gsm8k.temperature=$T \
    ++gsm8k.greedy_steps=$GREEDY ++gsm8k.sampler=$SAMPLER ++gsm8k.revise=$REVISE ++gsm8k.late_pad=$LATE ${BS:+gsm8k.batch_size=$BS} $BASE "${EXTRA[@]}" || echo "FAILED $N T=$T"
done; done

python - "$OUT" "$TAG" "${NAMES[*]}" "${PAIRS[*]}" <<'EOF'
import glob, json, math, os, sys
root, tag, names, pairs = sys.argv[1], sys.argv[2], sys.argv[3].split(), [x.split(':') for x in sys.argv[4].split()]
names = list(dict.fromkeys(names + [n for ab in pairs for n in ab])); D = {}
for f in glob.glob(f'{root}/*/{tag}/T*/gsm8k_steps*.json'): d = json.load(open(f)); D[(os.path.relpath(f, root).split(os.sep)[0], d['temperature'], d['steps'], d['greedy_steps'])] = [r['correct'] for r in d['records']]
p = lambda w, l: 1.0 if w + l == 0 else min(1.0, 2 * sum(math.comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l))  # exact McNemar
vs = lambda x, y: (lambda w, l: f'+{w}/-{l} p={p(w, l):.3f}')(sum(a > b for a, b in zip(x, y)), sum(b > a for a, b in zip(x, y))) if x and y else ''  # +x only / -y only
acc = lambda x: f'{100 * sum(x) / len(x):.2f}' if x else '-'
rows = ['\t'.join(['T', 'steps', 'greedy'] + [c for n in names for c in (n, f'{n} vs greedy0')] + [f'{a} - {b}' for a, b in pairs])]
for t, s, k in sorted({key[1:] for key in D if key[0] in names}, key=lambda x: (-x[0], x[1], x[2])):
  g = lambda n, j=k: D.get((n, t, s, j))
  rows.append('\t'.join([str(t), str(s), str(k)] + [c for n in names for c in (acc(g(n)), vs(g(n), g(n, 0)) if k else '')] + [f'{100 * (sum(g(a)) - sum(g(b))) / len(g(a)):+.2f} ({vs(g(a), g(b))})' if g(a) and g(b) else '' for a, b in pairs]))
txt = '\n'.join(rows) + '\n'; print(txt); open(f'{root}/summary_{tag}.tsv', 'w').write(txt)
EOF