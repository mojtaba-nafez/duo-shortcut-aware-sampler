

sbatch -p gpu -A balm /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/train_duo524_continue.sh


LAMBDA=0.0  sbatch scripts/train_tinygsm.sh 


LAMBDA=0.02  sbatch scripts/train_tinygsm.sh 



LAMBDA=0.02 MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/train_tinygsm.sh


LAMBDA=0.0 MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/train_tinygsm.sh


LAMBDA=0.02 MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -p gpu -A balm slurm_scripts/idiap/train/train_tinygsm.sh
LAMBDA=0.0  MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo.ckpt sbatch -p gpu -A balm slurm_scripts/idiap/train/train_tinygsm.sh


=========


RUN_NAME=duo-ft-owt-ctr0.02-len1024-3090-v2 sbatch -p gpu -A balm slurm_scripts/idiap/train/train_duo524_continue_rtx_3090.sh


==========


for L in 0.02 0.0; do LAMBDA=$L MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo_nohp.ckpt \
  sbatch -p gpu -A balm --time=1-06:00:00 /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/train_tinygsm_rtx_3090.sh; done



cd /idiap/temp/mnafez/research/duo
RUN_NAME=duo-ft-owt-ctr0.02-len1024-3090-v2 sbatch -p gpu -A balm slurm_scripts/idiap/train/train_duo524_continue_rtx_3090.sh
scancel 3839378 3839379
for L in 0.02 0.0; do LAMBDA=$L MAX_STEPS=30000 FINETUNE=/idiap/temp/mnafez/research/duo/weights/tinygsm/duo_nohp.ckpt \
  sbatch -p gpu -A balm --time=1-06:00:00 slurm_scripts/idiap/train/train_tinygsm_rtx_3090.sh; done



cd /idiap/temp/mnafez/research/duo
scancel 3839656        # so it doesn't restart after the cleanup
# replace slurm_scripts/idiap/train/train_tinygsm_scratch_h100.sh with the new file I sent, then:
sbatch -p gpu -A balm 


sbatch -p gpu -A balm --qos=prio-salonika_unitable-4d --time=4-12:00:00 /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/training_tiny_gsm_2xh100.sh
squeue -u $USER --start


RUN_NAME=duo-ft-owt-ctr0.02-len1024-3090-v2 sbatch -p gpu -A balm slurm_scripts/idiap/train/train_duo524_continue_rtx_3090.sh





CTRL=ctr0.0-scratch-50k=/idiap/temp/mnafez/research/duo/outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/2-50000.ckpt bash /idiap/temp/mnafez/research/duo/slurm_scripts/idiap/train/eval_tinygsm_small.sh


/idiap/temp/mnafez/research/duo/outputs/duo-tinygsm-ctr0.02-scratch-h100/checkpoints/2-50000.ckpt