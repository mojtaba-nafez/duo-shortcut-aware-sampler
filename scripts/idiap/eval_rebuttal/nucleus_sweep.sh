#!/usr/bin/env bash
# Nucleus (top-p) sweep for a DUO/UDLM checkpoint in the duo repo. sampling.p_nucleus is built in (filters the denoiser's x0 prediction in
# _get_posterior_from_xt, renormalized), so no code change is needed. The greedy tail (argmax) is not affected by p.
# Run from the duo repo root. Resumable: settings whose output json exists are skipped. Smoke test: SMOKE=1 bash scripts/idiap/eval_rebuttal/nucleus_sweep.sh
set -euo pipefail

D=/idiap/temp/mnafez/research/duo/our-cscs-trained-checkpoints
RUNS=(  # name | checkpoint | greedy-tail steps g  (sampling.steps = 512 - g, so T = 512 in total)
  "duo-ctr-reg|$D/duo-17B-clean-loss-term-time-dependent-0-02/last.ckpt|10"   # CTR-Reg: 502 ancestral + 10 greedy
  "duo-nelbo|$D/our-pretrain-weights/duo-17B/last.ckpt|1"                     # NELBO-only: 511 ancestral + 1 greedy (DUO's default sampler)
)
PS="0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 1.0"
BS=16; NB=8                                  # 8 x 128 = 1,024 samples (raise BS / lower NB if GPU memory allows)
OUT=$PWD/results/nucleus_sampling
if [[ "${SMOKE:-0}" == 1 ]]; then PS="0.6 1.0"; NB=4; OUT=$PWD/results/nucleus_sampling_smoke; fi
mkdir -p $OUT/logs; echo "started $(date) | host $(hostname) | git $(git rev-parse --short HEAD 2>/dev/null || echo none) | p=$PS | n=$((BS*NB)) | runs: ${RUNS[*]}" >> $OUT/RUN_INFO.txt

for R in "${RUNS[@]}"; do IFS='|' read -r NAME CKPT G <<< "$R"; for P in $PS; do
  tag=$NAME-greedy-$G-p$P; js=$OUT/$tag.json; log=$OUT/logs/$tag.log
  if [[ -s $js ]]; then echo "skip $tag (done)"; continue; fi
  if [[ $G -gt 0 ]]; then NR="sampling.noise_removal=greedy +sampling.noise_removal_steps=$G"; else NR="sampling.noise_removal=ancestral"; fi  # g=0: use the same setting as your g=0 rows in the paper
  echo "=== $tag  $(date +%H:%M)"
  python main.py mode=sample_eval data=openwebtext-split algo=duo_base eval.checkpoint_path=$CKPT sampling.steps=$((512 - G)) sampling.p_nucleus=$P \
    +wandb.offline=true +shortcut_removal=False +latent_noise=False +use_trained_scaling_factor=False +activate_nvib_noise=False \
    model.length=512 loader.eval_batch_size=$BS loader.batch_size=$BS sampling.num_sample_batches=$NB eval.gen_ppl_eval_model_name_or_path=gpt2-large \
    $NR eval.generated_samples_path=$js > $log 2>&1 || { echo "!! $tag failed, see $log"; exit 1; }
done; done

python - "$OUT" <<'EOF'
import json, glob, os, re, sys, csv
out = sys.argv[1]; rows = []
def find(d, pat):  # first numeric value whose key matches pat (the json layout of sample_eval may differ between repo versions)
    for k, v in d.items():
        if re.search(pat, k, re.I) and isinstance(v, (int, float)): return v
for f in sorted(glob.glob(f"{out}/*-greedy-*-p*.json")):
    d = json.load(open(f)); name, g, p = re.search(r"([^/]+)-greedy-(\d+)-p([\d.]+)\.json$", f).groups()
    rows.append(dict(model=name, g=int(g), top_p=float(p), gen_ppl=find(d, r"gen.?ppl|ppl"), entropy=find(d, r"entropy"), n=len(d.get("text_samples", d.get("samples", [])))))
rows.sort(key=lambda r: (r["model"], r["top_p"]))
with open(f"{out}/summary.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
EOF
echo "finished $(date)" >> $OUT/RUN_INFO.txt