#!/bin/bash
#$ -q gpu.q
#$ -l gpu=1
#$ -N s4d_loso_3class
#$ -o /path/to/experiments/logs/loso_3class.out
#$ -e /path/to/experiments/logs/loso_3class.err
#$ -cwd

export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_HOME=/usr/local/cuda-12.4
export PATH=$CUDA_HOME/bin:~/bin:$PATH
export LD_LIBRARY_PATH=/path/to/.conda/envs/s4d/lib:/usr/lib64:/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH

source /usr/local/miniconda/etc/profile.d/conda.sh
conda activate s4d

echo "Job started: $(date)"
echo "Running on node: $(hostname)"
echo "GPU(s): $CUDA_VISIBLE_DEVICES"
nvidia-smi

python /path/to/experiments/scripts/train_loso_3class.py \
    --videos_dir  /path/to/data/videos \
    --frames_dir  /path/to/data/frames \
    --csvs_dir    /path/to/data/csvs \
    --checkpoint  /path/to/S4D/finetune/checkpoints/pretrain/voxceleb2+AffectNet/vit_base_voxceleb2+affectnet_100.pt \
    --output_dir  /path/to/experiments/results/loso_3class \
    --epochs        30 \
    --warmup_epochs 5 \
    --warmup_lr     1e-3 \
    --batch_size    8 \
    --lr            5e-5 \
    --num_workers   4

echo "Job finished: $(date)"
