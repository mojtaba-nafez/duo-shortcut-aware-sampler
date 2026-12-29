#!/usr/bin/env bash
# Submit the GSM8K step sweep as single-GPU jobs that each stay under 8 h: one job per (checkpoint, sampler, temperature, step
# group). Results already in OUT are skipped (a job whose results all exist is not submitted), so re-running this script only
# resubmits what is missing. Run it from a login node with the duo env active. When all jobs are done, write the tables with
#   bash slurm_scripts/idiap/eval_rebuttal/eval_gsm8k.sh --summary-only --sampler ancestral  --ckpt sflm_duo=... --ckpt scratch_best=... --out OUT
#   bash slurm_scripts/idiap/eval_rebuttal/eval_gsm8k.sh --summary-only --sampler confidence --ckpt sflm_duo=... --ckpt scratch_best=... --out OUT
# Settings (environment variables, defaults in brackets):
#   NAMES ["sflm_duo scratch_best"]  checkpoint paths are read from their earlier results in OUT; CKPTS="name=/path ..." overrides
#   ANC_TEMPS ["1.0 0.1"]  CONF_TEMPS ["1.0 0.1 0.0"]  STEP_GROUPS ["1024 512 32,64,128,256"]  (one job per group)
#   GRES [gpu:rtx3090:1]  PART [gpu]  TIME [07:59:00]  MEM [32G]  BS [16]  OUT [<repo>/outputs/gsm8k_scratch]   DRY=1: print, do not submit
set -e
R=/idiap/temp/mnafez/research/duo; E=$R/slurm_scripts/idiap/eval_rebuttal/eval_gsm8k.sh; OUT=${OUT:-$R/outputs/gsm8k_scratch}
GRES=${GRES:-gpu:rtx3090:1}; PART=${PART:-gpu}; TIME=${TIME:-07:59:00}; MEM=${MEM:-32G}; BS=${BS:-16}
NAMES=${NAMES:-"sflm_duo scratch_best"}; ANC_TEMPS=${ANC_TEMPS:-"1.0 0.1"}; CONF_TEMPS=${CONF_TEMPS:-"1.0 0.1 0.0"}; STEP_GROUPS=${STEP_GROUPS:-"1024 512 32,64,128,256"}
ckpt_of() { python -c "import glob, json, sys; f = sorted(glob.glob(f'{sys.argv[1]}/*/T*/gsm8k_steps*_T*.json')); print(json.load(open(f[0]))['checkpoint'] if f else '')" $OUT/$1 2>/dev/null; }
if [ -z "$CKPTS" ]; then for N in $NAMES; do P=$(ckpt_of $N); [ -n "$P" ] || { echo "no earlier result for $N in $OUT: set CKPTS=\"$N=/path.ckpt ...\""; exit 1; }; CKPTS+="$N=$P "; done; fi
mkdir -p $R/logs-train-slurm; n=0; skip=0
for C in $CKPTS; do N=${C%%=*}; [ -f "${C#*=}" ] || { echo "missing checkpoint: $C"; exit 1; }; echo "$N <- ${C#*=}"
  for S in ancestral confidence; do TAG=$([ $S = confidence ] && echo confidence-revise || echo ancestral); TS=$([ $S = confidence ] && echo $CONF_TEMPS || echo $ANC_TEMPS)
    for T in $TS; do for G in $STEP_GROUPS; do
      todo=$(for s in ${G//,/ }; do [ -f $OUT/$N/$TAG/T$T/gsm8k_steps${s}_T${T}_greedy10.json ] || echo $s; done | paste -sd, -)
      [ -n "$todo" ] || { skip=$((skip + 1)); continue; }
      cmd=(sbatch --gres=$GRES --partition=$PART --time=$TIME --mem=$MEM --cpus-per-task=4 --job-name=g8k-$N-$S-T$T-${todo//,/-} $E --ckpt $C --sampler $S --temps $T --steps $todo --bs $BS --out $OUT)
      if [ -n "$DRY" ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi; n=$((n + 1))
    done; done
  done
done
echo "$n jobs $([ -n "$DRY" ] && echo 'to submit (dry run)' || echo submitted), $skip already complete; logs in $R/logs-train-slurm/g8k-*"