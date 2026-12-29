#!/usr/bin/env bash
#SBATCH --job-name=duo-sudoku
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --time=0-12:00:00
#SBATCH --output=/idiap/temp/mnafez/research/duo/logs/slurm_train/%x-%j.out
#SBATCH --error=/idiap/temp/mnafez/research/duo/logs/slurm_train/%x-%j.err
# Sudoku with DUO: NELBO only vs NELBO + CTR-Reg, S-FLM setup (arXiv:2605.11125: DiT 8 x 512, 20k steps, batch 256, lr 3e-4,
# 48k/2k puzzles per difficulty, 180 sampling steps), on one GPU: generate puzzles, train every (difficulty, lambda) run,
# evaluate them all, write summary tables. Uses only new files (sudoku.py, sudoku_main.py, configs/data/sudoku.yaml), so
# jobs running main.py from this repo are unaffected. Finished runs and evals are skipped; a stopped run resumes from last.ckpt.
# Only checkpoints that reached --steps are evaluated, and an eval is redone when its checkpoint is newer than its results.
# usage: [sbatch [sbatch options]] run_sudoku.sh [options] [-- extra Hydra overrides for training]
#   --stage S          all (default) | data | train | eval
#   --difficulty LIST  easy,medium,hard (40 / 35 / 30 givens)
#   --lambda LIST      0,0.02 (CTR-Reg weights; each lambda > 0 run is compared with the lambda = 0 run of the same difficulty and seed)
#   --ctr-power P      CTR-Reg weight x (1 - t)^P (default 0: constant, the paper's main setting)
#   --ctr-cutoff C     CTR-Reg only for t < C (default 1.1: always on; the TinyGSM runs used P=1, C=0.5)
#                      run names: <difficulty>-lam<lambda>[-p<P>c<C>]-s<seed>; the schedule tag is added to lambda > 0 runs only
#                      when it differs from the default, so a new schedule trains a new run and reuses the existing lambda = 0 control
#   --seed LIST        training and sampling seeds, e.g. 1,2,3 (default 1): every (difficulty, lambda) is trained once per seed;
#                      the eval stage ends with analysis/seed_table.py (mean +- std over seeds) when that file is in the repo
#   --steps N          training steps (default 20000)
#   --batch B          global batch size (default 256)
#   --parallel N       training runs at the same time on the GPU (default 1; 2 fits easily on an H100)
#   --n-train/--n-valid/--n-test N   puzzles per difficulty (default 48000 / 2000 / 2000)
#   --data-seed K      puzzle generation seed (default 0)
#   --eval-steps LIST  sampling steps (default 180)
#   --temps LIST       sampling temperatures (default 1.0,0.1)
#   --greedy G         greedy-tail steps scored after the sampler (default 10; the plain file has no _greedy suffix)
#   --ckpt NAME        checkpoint to evaluate: last (default) | best (lowest validation NELBO, saved by checkpoint_monitor);
#                      best results go to eval/<run>/<sampler>-best/ and summary_<sampler>-best.tsv
#   --sampler NAME     ancestral (default) | confidence;  --freeze: the confidence sampler freezes accepted cells
#   --split NAME       test (default) | valid
#   --out DIR          results root (default <repo>/outputs/sudoku): train/<run>/, train/<run>.log, eval/<run>/<sampler>/T<temp>/;
#                      with a non-default --n-train or --steps the default is outputs/sudoku_n<N>_s<steps>, so other setups never resume these runs
#   --repo DIR         repo root (default /idiap/temp/mnafez/research/duo)
#   --no-wandb         do not log to wandb
# examples:
#   sbatch run_sudoku.sh                                         (all 6 runs, then eval)
#   sbatch run_sudoku.sh --difficulty hard --parallel 2
#   bash run_sudoku.sh --difficulty hard --seed 1,2,3 --parallel 3       (three seeds of each run, three trainings at a time)
#   bash run_sudoku.sh --stage eval --sampler confidence --temps 0.0      (inside a GPU session)
set -e
STAGE=all; DIFF=easy,medium,hard; LAMS=0,0.02; POWER=0.0; CUTOFF=1.1; SEED=1; STEPS=20000; BATCH=256; PAR=1; NTR=48000; NVA=2000; NTE=2000; DSEED=0; CKN=last
ESTEPS=180; TEMPS=1.0,0.1; GREEDY=10; SAMPLER=ancestral; REVISE=true; SPLIT=test; OUT=; REPO=/idiap/temp/mnafez/research/duo; WANDB=1; EXTRA=()
while (($#)); do case $1 in
  --stage) STAGE=$2; shift 2;; --difficulty) DIFF=$2; shift 2;; --lambda) LAMS=$2; shift 2;; --ctr-power) POWER=$2; shift 2;; --ctr-cutoff) CUTOFF=$2; shift 2;;
  --seed) SEED=$2; shift 2;; --steps) STEPS=$2; shift 2;; --batch) BATCH=$2; shift 2;; --parallel) PAR=$2; shift 2;; --n-train) NTR=$2; shift 2;;
  --n-valid) NVA=$2; shift 2;; --n-test) NTE=$2; shift 2;; --data-seed) DSEED=$2; shift 2;; --eval-steps) ESTEPS=$2; shift 2;; --temps) TEMPS=$2; shift 2;;
  --greedy) GREEDY=$2; shift 2;; --sampler) SAMPLER=$2; shift 2;; --freeze) REVISE=false; shift;; --split) SPLIT=$2; shift 2;; --out) OUT=$2; shift 2;;
  --repo) REPO=$2; shift 2;; --ckpt) CKN=$2; shift 2;; --no-wandb) WANDB=0; shift;; --) shift; EXTRA=("$@"); break;; -h|--help) grep '^# ' "$0" | cut -c3-; exit 0;;
  *) echo "unknown argument: $1 (try --help)"; exit 1;;
esac; done
[[ $STAGE =~ ^(all|data|train|eval)$ ]] || { echo "--stage must be all, data, train or eval"; exit 1; }
[[ $SAMPLER =~ ^(ancestral|confidence)$ ]] || { echo "--sampler must be ancestral or confidence"; exit 1; }
[[ $CKN =~ ^(last|best)$ ]] || { echo "--ckpt must be last or best"; exit 1; }
DIFF=${DIFF// /}; LAMS=${LAMS// /}; SEED=${SEED// /}; ESTEPS=${ESTEPS// /}; TEMPS=${TEMPS// /}; OUT=$(realpath -m "${OUT:-$REPO/outputs/sudoku$( [[ $NTR == 48000 && $STEPS == 20000 ]] || echo _n${NTR}_s${STEPS} )}"); DATA=$REPO/data/sudoku
SCHED=$(awk -v p=$POWER -v c=$CUTOFF 'BEGIN { s = (p == 0 && c > 1) ? "" : "-p" p "c" c; print s }')  # empty for the default schedule (constant, always on)
rname() { awk -v l=$2 'BEGIN { exit !(l == 0) }' && echo $1-lam$2-s$3 || echo $1-lam$2$SCHED-s$3; }  # run name for (difficulty, lambda, seed)
TAG=$SAMPLER; [ $SAMPLER = confidence ] && TAG+=-$([ $REVISE = true ] && echo revise || echo freeze); L=$( ((GREEDY > 0)) && echo _greedy$GREEDY || true ); [ $CKN = last ] || TAG+=-$CKN
gcd() { local a=$1 b=$2 t; while ((b)); do t=$b; b=$((a % b)); a=$t; done; echo $a; }
CK=$(gcd $STEPS 1000); VAL=$(( STEPS < 5000 ? STEPS : 5000 ))  # save last.ckpt every CK steps (a divisor of STEPS, so also at the end); validate every VAL
cd $REPO && mkdir -p $OUT/train $OUT/eval $REPO/logs/slurm_train
for f in sudoku.py sudoku_main.py configs/data/sudoku.yaml tinygsm.py; do [ -f $f ] || { echo "missing $REPO/$f (copy the Sudoku files into the repo first)"; exit 1; }; done
module load cuda/12.8.0; source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh; conda activate duo
export PYTHONUNBUFFERED=1 USE_TF=0 TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
[ $STAGE = data ] || nvidia-smi -L >/dev/null 2>&1 || { echo 'No GPU visible: submit with sbatch, or run bash inside a GPU session'; exit 1; }
DARGS="data=sudoku data.cache_dir=$DATA data.n_train=$NTR data.n_valid=$NVA data.n_test=$NTE data.data_seed=$DSEED"
MARGS="model=small model.hidden_size=512 model.n_blocks=8 model.n_heads=8 model.length=180 algo=duo_base +shortcut_removal=False +latent_noise=False"  # + seed=<seed of the run>
NAMES=(); for D in ${DIFF//,/ }; do for SD in ${SEED//,/ }; do for LAM in ${LAMS//,/ }; do NAMES+=($(rname $D $LAM $SD)); done; done; done
step_of() { python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['global_step'])" $1 2>/dev/null || echo 0; }
last_ckpt() { ls -t $1/checkpoints/last*.ckpt 2>/dev/null | head -1; }  # newest last*.ckpt (Lightning writes last-v1.ckpt if the save interval changed)

if [[ $STAGE == all || $STAGE == data ]]; then  # CPU only; skipped for difficulties already cached
  python -u sudoku.py generate --out $DATA --difficulty $DIFF --n-train $NTR --n-valid $NVA --n-test $NTE --seed $DSEED --workers ${SLURM_CPUS_PER_TASK:-$(nproc)}
fi

train_one() {  # $1 = run name; output in $OUT/train/<name>/, log in $OUT/train/<name>.log
  local N=$1 D=${1%%-*} LAM=${1#*-lam}; LAM=${LAM%%-*}; local R=$OUT/train/$N; local C=$(last_ckpt $OUT/train/$1)
  [ -n "$C" ] && [ "$(step_of $C)" -ge $STEPS ] && { echo "DONE already: $N"; return 0; }
  [ -n "$C" ] && ! grep -q "n_train: $NTR$" $R/.hydra/config.yaml 2>/dev/null && { echo "REFUSING to resume $N: it was trained with another --n-train (use a different --out)"; return 1; }
  echo "=== train $N: lambda=$LAM (power $POWER, cutoff $CUTOFF), $STEPS steps, batch $BATCH -> $R   (tail -f $R.log)"
  MASTER_PORT=$((20000 + RANDOM % 20000)) python -u sudoku_main.py $DARGS data.difficulty=$D $MARGS seed=${N##*-s} hydra.run.dir=$R \
    loader.global_batch_size=$BATCH loader.batch_size=$BATCH loader.eval_batch_size=$BATCH loader.num_workers=4 trainer.devices=1 trainer.accumulate_grad_batches=1 \
    trainer.max_steps=$STEPS trainer.val_check_interval=$VAL eval.generate_samples=False checkpointing.resume_from_ckpt=true checkpointing.resume_ckpt_path=${C:-$R/checkpoints/last.ckpt} \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=$CK callbacks.checkpoint_every_n_steps.save_top_k=0 callbacks.checkpoint_every_n_steps.save_last=true \
    +algo.clean_conf_lambda=$LAM +algo.clean_conf_time_power=$POWER +algo.clean_conf_t_threshold=$CUTOFF \
    $( ((WANDB)) && echo "wandb.name=sudoku-$N" || echo "~wandb" ) "${EXTRA[@]}" > $R.log 2>&1 && echo "finished $N" || echo "FAILED $N (see $R.log)"
}
if [[ $STAGE == all || $STAGE == train ]]; then
  for N in "${NAMES[@]}"; do while (( $(jobs -rp | wc -l) >= PAR )); do wait -n || true; done; train_one $N & sleep 5; done; wait
fi

if [[ $STAGE == all || $STAGE == eval ]]; then
  for N in "${NAMES[@]}"; do C=$(ls -t $OUT/train/$N/checkpoints/$CKN*.ckpt 2>/dev/null | head -1); [ -n "$C" ] || { echo "MISSING $OUT/train/$N/checkpoints/$CKN.ckpt, skipping $N"; continue; }
    S=$(step_of $C); [ $CKN = best ] || (( S >= STEPS )) || { echo "INCOMPLETE $N: checkpoint at step $S of $STEPS, not evaluated (see $OUT/train/$N.log)"; continue; }
    for T in ${TEMPS//,/ }; do E=$OUT/eval/$N/$TAG/T$T; F=$E/sudoku_steps${ESTEPS##*,}_T$T$L.json
      [ $F -nt $C ] && { echo "DONE already: $E"; continue; }  # re-evaluated if the checkpoint is newer than the results
      echo "=== eval $N ($(basename $C), step $S): $TAG, T=$T, steps=[$ESTEPS], greedy=$GREEDY, $SPLIT split -> $E"
      python -u sudoku_main.py mode=sudoku_eval $DARGS data.difficulty=${N%%-*} $MARGS seed=${N##*-s} eval.checkpoint_path=$C hydra.run.dir=$E trainer.devices=1 '~wandb' \
        ++sudoku_eval.output_dir=$E ++sudoku_eval.split=$SPLIT "++sudoku_eval.steps=[$ESTEPS]" ++sudoku_eval.temperature=$T ++sudoku_eval.greedy_steps=$GREEDY \
        ++sudoku_eval.sampler=$SAMPLER ++sudoku_eval.revise=$REVISE || echo "FAILED eval $N T=$T"
    done
  done
  PAIRS=(); for E in $OUT/eval/*-lam*-s*/$TAG; do N=${E%/*}; N=${N##*/}; C=${N%%-lam*}-lam0-s${N##*-s}; [[ $N != $C && -d $OUT/eval/$C/$TAG ]] && PAIRS+=($N:$C); done  # every run evaluated with this sampler vs its lambda = 0 control
  python sudoku.py summarize $OUT/eval --tag $TAG --pairs "${PAIRS[*]}"
  [ -f analysis/seed_table.py ] && python analysis/seed_table.py $OUT/eval --tag $TAG | tee $OUT/eval/seeds_$TAG.txt || true  # mean +- std over seeds
fi