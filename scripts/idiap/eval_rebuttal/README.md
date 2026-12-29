# Rebuttal evaluation commands (Idiap)

The commands that were run for the rebuttal experiments. Run them from the
repo root; [../README.md](../README.md#eval_rebuttal-rebuttal-experiments)
describes the scripts.

## Sudoku, seeds 1-4 (S-FLM setup)

Run on a GPU node. `scripts/idiap/train/run_sudoku_go.sh` holds the same
commands, and the `srun` line at the end runs that file.

```bash
source /idiap/temp/mnafez/miniconda3/bin/activate && conda activate duo && cd /idiap/temp/mnafez/research/duo
mkdir -p logs/sudoku
S=scripts/idiap/train/run_sudoku.sh; A="--difficulty hard --n-train 200000 --n-test 5000 --steps 50000 --lambda 0,0.02 --ctr-power 1 --ctr-cutoff 0.5 --seed 1,2,3,4"
nohup bash -c "bash $S $A --parallel 4 && bash $S $A --stage eval --sampler confidence --temps 0.0" > logs/sudoku/sudoku_seeds34.log 2>&1 &
tail -f logs/sudoku/sudoku_seeds34.log
#  srun -p gpu -A balm -t 07:30:00 --gres=gpu:h100:1 --mem=80GB --cpus-per-task=16 --pty bash /idiap/temp/mnafez/research/duo/scripts/idiap/train/run_sudoku_go.sh
```

## GSM8K eval of one checkpoint with `main.py`

```bash
python -u -m main \
    mode=gsm8k_eval \
    eval.checkpoint_path=/idiap/temp/mnafez/research/duo/outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/11-250000.ckpt \
    hydra.run.dir=/idiap/temp/mnafez/research/duo/outputs/temp/250000 \
    gsm8k.output_dir=/idiap/temp/mnafez/research/duo/outputs/250000 \
    gsm8k.steps='[32,128]' \
    gsm8k.temperature=1.0 \
    ++gsm8k.greedy_steps=10 \
    ++gsm8k.sampler=ancestral \
    ++gsm8k.revise=true \
    gsm8k.batch_size=16 \
    data=tiny-gsm \
    model=small \
    model.length=512 \
    algo=duo_base \
    +shortcut_removal=False \
    +latent_noise=False
```

## GSM8K: from-scratch CTR-Reg (`best.ckpt`) vs S-FLM's DUO

Quick runs with `bash`, on a GPU node:

```bash
cd /idiap/temp/mnafez/research/duo
E=/idiap/temp/mnafez/research/duo/scripts/idiap/eval_rebuttal/eval_gsm8k.sh; R=outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints
C="--ckpt scratch_best=$R/best.ckpt --ckpt sflm_duo=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo_nohp.ckpt --steps 32,128 --out outputs/gsm8k_scratch"
bash $E $C --bs 16 --temps 1.0                           # ancestral sampler (S-FLM protocol), then 10 greedy steps
bash $E $C --bs 16 --sampler confidence --temps 0.0      # confidence sampler, most likely token
```

The full grid, one job per line (each under 8 h):

```bash
cd /idiap/temp/mnafez/research/duo
E=scripts/idiap/eval_rebuttal/eval_gsm8k.sh
O=outputs/gsm8k_scratch
D=sflm_duo=weights/tinygsm/duo_nohp.ckpt
B=scratch_best=outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/best.ckpt

# 1) T = 1.0
sbatch $E --ckpt $D           --sampler ancestral  --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B           --sampler ancestral  --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $D --ckpt $B --sampler ancestral  --temps 1.0 --steps 512         --out $O   # 5.6 h
sbatch $E --ckpt $D           --sampler confidence --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B           --sampler confidence --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $D --ckpt $B --sampler confidence --temps 1.0 --steps 32,128,512  --out $O   # 7.6 h

# 2) T = 0.1
sbatch $E --ckpt $D           --sampler ancestral  --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B           --sampler ancestral  --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $D --ckpt $B --sampler ancestral  --temps 0.1 --steps 32,128,512  --out $O   # 7.6 h
sbatch $E --ckpt $D           --sampler confidence --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B           --sampler confidence --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $D --ckpt $B --sampler confidence --temps 0.1 --steps 32,128,512  --out $O   # 7.6 h

# 3) T = 0.0, confidence only
sbatch $E --ckpt $D --sampler confidence --temps 0.0 --steps 64,256,512,1024 --out $O   # 5.0 h
sbatch $E --ckpt $B --sampler confidence --temps 0.0 --steps 64,256,512,1024 --out $O   # 5.0 h
```

Summary tables, once the jobs are done:

```bash
bash $E --summary-only --sampler ancestral --ckpt $D --ckpt $B --out $O
bash $E --summary-only --sampler confidence --ckpt $D --ckpt $B --out $O
```

Predict-and-renoise sampler:

```bash
cd /idiap/temp/mnafez/research/duo
E=scripts/idiap/eval_rebuttal/eval_gsm8k.sh
O=outputs/gsm8k_scratch
D=sflm_duo=weights/tinygsm/duo_nohp.ckpt
B=scratch_best=outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/best.ckpt
Q=--qos=prio-embarrassing_abraid-6d
sbatch $Q $E --ckpt $D --sampler renoise --temps 1.0 --steps 512,64,1024,32 --out $O   # ~3.6 h
sbatch $Q $E --ckpt $B --sampler renoise --temps 1.0 --steps 512,64,1024,32 --out $O   # ~3.6 h
sbatch $Q $E --ckpt $D --sampler renoise --temps 0.1 --steps 512,1024,32 --out $O      # ~3.4 h
sbatch $Q $E --ckpt $B --sampler renoise --temps 0.1 --steps 512,1024,32 --out $O      # ~3.4 h

# bash $E --ckpt $D --ckpt $B --sampler renoise --temps 1.0,0.1 --steps 256,128 --out $O   # ~3.5 h
sbatch $Q $E --ckpt $D --ckpt $B --sampler renoise --temps 1.0,0.1 --steps 256,128 --out $O      # ~3.4 h

bash $E --summary-only --sampler renoise --ckpt $D --ckpt $B --out $O
```

## GSM8K: from-scratch CTR-Reg, last checkpoint

The same grid for `last.ckpt` (still named `scratch_best`), into
`outputs/gsm8k_scratch_last_checkpoint`:

```bash
cd /idiap/temp/mnafez/research/duo
E=scripts/idiap/eval_rebuttal/eval_gsm8k.sh
O=outputs/gsm8k_scratch_last_checkpoint
D=sflm_duo=weights/tinygsm/duo_nohp.ckpt
B=scratch_best=outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/last.ckpt

# 1) T = 1.0
sbatch $E --ckpt $B           --sampler ancestral  --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B --sampler ancestral  --temps 1.0 --steps 512         --out $O   # 5.6 h
sbatch $E --ckpt $B           --sampler confidence --temps 1.0 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B --sampler confidence --temps 1.0 --steps 32,128,512  --out $O   # 7.6 h

# 2) T = 0.1
sbatch $E --ckpt $B           --sampler ancestral  --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B --sampler ancestral  --temps 0.1 --steps 32,128,512  --out $O   # 7.6 h
sbatch $E --ckpt $B           --sampler confidence --temps 0.1 --steps 64,256,1024 --out $O   # 7.4 h
sbatch $E --ckpt $B --sampler confidence --temps 0.1 --steps 32,128,512  --out $O   # 7.6 h

# 3) T = 0.0, confidence only
sbatch $E --ckpt $B --sampler confidence --temps 0.0 --steps 64,256,512,1024 --out $O   # 5.0 h
```

Summary tables, and the predict-and-renoise sampler:

```bash
bash $E --summary-only --sampler ancestral --ckpt $D --ckpt $B --out $O
bash $E --summary-only --sampler confidence --ckpt $D --ckpt $B --out $O

Q=--qos=prio-embarrassing_abraid-6d
sbatch $Q $E --ckpt $B --sampler renoise --temps 1.0 --steps 512,64,1024,32 --out $O   # ~3.6 h
sbatch $Q $E --ckpt $B --sampler renoise --temps 0.1 --steps 512,1024,32 --out $O      # ~3.4 h
sbatch $Q $E --ckpt $B --sampler renoise --temps 1.0,0.1 --steps 256,128 --out $O      # ~3.4 h

bash $E --summary-only --sampler renoise --ckpt $D --ckpt $B --out $O
```
