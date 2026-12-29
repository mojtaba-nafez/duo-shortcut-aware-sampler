#!/usr/bin/env bash
#SBATCH --job-name=val_loss
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --partition=gpu
#SBATCH --time=0-10:00:00
#SBATCH --output=logs/slurm_eval/%x-%j.out
#SBATCH --error=logs/slurm_eval/%x-%j.err
#SBATCH --requeue

mkdir -p logs/slurm_eval
echo "======= Conda and CUDA ======="

module load CUDA

source /idiap/temp/mnafez/miniconda3/etc/profile.d/conda.sh
conda activate duo

echo "Python: $(which python)"
echo "CUDA_HOME: $CUDA_HOME"
echo "NVCC: $(which nvcc)"
echo "================================"

datasets=("openwebtext-split" "lm1b-gpt2" "ag_news" "scientific_papers_arxiv" "scientific_papers_pubmed" "wikitext103")

model="/idiap/temp/mnafez/research/duo/our-cscs-trained-checkpoints/duo-17B-clean-loss-term-time-dependent-0-02/last.ckpt"

for data in "${datasets[@]}"; do
    python -u -m main \
        mode=ppl_eval \
        loader.batch_size=16 \
        loader.eval_batch_size=16 \
        loader.eval_global_batch_size=16 \
        data=$data \
        data.insert_valid_eos=False \
        model=small \
        algo=duo_base \
        model.length=512 \
        eval.checkpoint_path=$model \
        sampling.num_sample_batches=0 \
        +wandb.offline=true \
        +shortcut_removal=False \
        +latent_noise=False \
        +use_trained_scaling_factor=False \
        +activate_nvib_noise=False \
        +val_loss_save_path="/idiap/temp/mnafez/research/duo/results/validation_nelbo_split/${data}_duo_ctr_reg"
done


model="/idiap/temp/mnafez/research/duo/our-cscs-trained-checkpoints/our-pretrain-weights/duo-17B/last.ckpt"

for data in "${datasets[@]}"; do
    python -u -m main \
        mode=ppl_eval \
        loader.batch_size=16 \
        loader.eval_batch_size=16 \
        loader.eval_global_batch_size=16 \
        data=$data \
        data.insert_valid_eos=False \
        model=small \
        algo=duo_base \
        model.length=512 \
        eval.checkpoint_path=$model \
        sampling.num_sample_batches=0 \
        +wandb.offline=true \
        +shortcut_removal=False \
        +latent_noise=False \
        +use_trained_scaling_factor=False \
        +activate_nvib_noise=False \
        +val_loss_save_path="/idiap/temp/mnafez/research/duo/results/validation_nelbo_split/${data}_duo"
done