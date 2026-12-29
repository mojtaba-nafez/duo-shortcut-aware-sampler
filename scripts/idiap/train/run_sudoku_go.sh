source /idiap/temp/mnafez/miniconda3/bin/activate && conda activate duo && cd /idiap/temp/mnafez/research/duo
mkdir -p logs/sudoku
S=scripts/idiap/train/run_sudoku.sh; A="--difficulty hard --n-train 200000 --n-test 5000 --steps 50000 --lambda 0,0.02 --ctr-power 1 --ctr-cutoff 0.5 --seed 1,2,3,4"
nohup bash -c "bash $S $A --parallel 4 && bash $S $A --stage eval --sampler confidence --temps 0.0" > logs/sudoku/sudoku_seeds34.log 2>&1 &
tail -f logs/sudoku/sudoku_seeds34.log
#  srun -p gpu -A balm -t 07:30:00 --gres=gpu:h100:1 --mem=80GB --cpus-per-task=16 --pty bash /idiap/temp/mnafez/research/duo/scripts/idiap/train/run_sudoku_go.sh