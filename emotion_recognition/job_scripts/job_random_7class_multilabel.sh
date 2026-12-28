#!/bin/bash
#$ -q gpu.q
#$ -l gpu=1
#$ -N s4d_random_7class_ml
#$ -o /path/to/experiments/logs/random_7class_multilabel.out
#$ -e /path/to/experiments/logs/random_7class_multilabel.err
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

python /path/to/experiments/scripts/train_random_7class_multilabel.py \
    --videos_dir  /path/to/data/videos \
    --frames_dir  /path/to/data/frames \
    --csvs_dir    /path/to/data/csvs \
    --checkpoint  /path/to/S4D/finetune/checkpoints/pretrain/voxceleb2+AffectNet/vit_base_voxceleb2+affectnet_100.pt \
    --output_dir  /path/to/experiments/results/random_7class_multilabel \
    --epochs        50 \
    --warmup_epochs 8 \
    --warmup_lr     1e-3 \
    --batch_size    16 \
    --lr            5e-5 \
    --aux_weight    0.3 \
    --num_workers   4

echo "Job finished: $(date)"
