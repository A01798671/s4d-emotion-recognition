"""
File: export_predictions_random_3class.py
Author: Alberto Cebreros
Date: 2026-09-02
Description:
    Loads the best checkpoint saved by train_random_3class.py, re-creates
    the same stratified 80/20 split (same random_state, so it reproduces
    exactly the same test set used during training), runs inference on
    the test videos, and exports one row per video with its prediction
    for downstream analysis at the individual-sample level.
Usage:
    python export_predictions_random_3class.py \
        --videos_dir  /path/to/videos \
        --frames_dir  /path/to/frames_cache \
        --csvs_dir    /path/to/csv_annotations \
        --checkpoint  /path/to/results/random_3class_v2_updated_data/best_model.pth \
        --output_json /path/to/results/random_3class_v2_updated_data/predictions_per_video.json
Dependencies:
    - Python 3.9
    - pandas
    - numpy
    - scikit-learn
    - torch, torchvision
    - timm (for the S4D model registry)
    - Pillow
"""

import os
import sys
import json
import argparse
import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.insert(0, '/path/to/S4D/finetune')
from timm.models import create_model
import s4d.videomae  # noqa: F401 - importing this registers the S4D model with timm


# =>> CONFIG

VALENCE_MAP = {
    'Happiness': 'Positive',
    'Neutral':   'Neutral',
    'Surprise':  'Neutral',
    'Sadness':   'Negative',
    'Fear':      'Negative',
    'Anger':     'Negative',
    'Disgust':   'Negative',
}
VALENCE_TO_IDX = {
    'Positive': 0,
    'Neutral':  1,
    'Negative': 2,
}
CLASS_NAMES    = ['Positive', 'Neutral', 'Negative']
NUM_CLASSES    = 3
NUM_FRAMES     = 16
INPUT_SIZE     = 160
VALID_EMOTIONS = set(VALENCE_MAP.keys())


# =>> DATASET

T_test = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


class FrameDataset(Dataset):
    """Reads pre-extracted JPG frames from disk and samples NUM_FRAMES of them evenly per clip."""

    def __init__(self, samples, frames_dir):
        """
        Args:
            samples (list[tuple[str, int, str]]):
                (video_id, valence_index, user_id) triples.
            frames_dir (str):
                Root directory containing one sub-folder of frames per video.
        """
        self.samples    = samples
        self.frames_dir = frames_dir

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid, label, user_id = self.samples[idx]
        folder = os.path.join(self.frames_dir, vid)

        frame_files = sorted([f for f in os.listdir(folder) if f.endswith('.jpg')])
        if not frame_files:
            video = torch.zeros(3, NUM_FRAMES, INPUT_SIZE, INPUT_SIZE)
        else:
            indices = np.linspace(0, len(frame_files) - 1, NUM_FRAMES, dtype=int)
            imgs = [T_test(Image.open(os.path.join(folder, frame_files[i])).convert('RGB'))
                    for i in indices]
            video = torch.stack(imgs).permute(1, 0, 2, 3)  # -> (C, T, H, W)

        return video, label, vid, user_id


# =>> MODEL

def build_model():
    """Build the S4D model architecture (weights are loaded separately from the checkpoint)."""
    moe_config = {
        'type': 'moe_adapters',
        'layers': list(range(6, 12)),
        'num_experts': 8,
        'top_k': 2,
        'capacity_factor': 1.0,
    }
    model = create_model(
        'vitmoe_base_patch16_160',
        pretrained=False,
        num_classes=NUM_CLASSES,
        all_frames=NUM_FRAMES,
        tubelet_size=2,
        drop_rate=0.,
        drop_path_rate=0.1,
        attn_drop_rate=0.,
        drop_block_rate=None,
        use_mean_pooling=True,
        init_scale=0.001,
        moe=moe_config,
        multi_head=[NUM_CLASSES, NUM_CLASSES],
        keys=['image', 'video'],
    )
    model.head = nn.ModuleDict({
        'image': nn.Linear(model.embed_dim, NUM_CLASSES),
        'video': nn.Linear(model.embed_dim, NUM_CLASSES),
    })
    return model


# =>> INFERENCE

@torch.no_grad()
def run_inference(model, loader, device):
    """
    Run the model over every video in the loader and collect per-video results.

    Returns:
        list[dict]: One entry per video with id, user, true/predicted
        labels, and the full class-probability distribution.
    """
    model.eval()
    results = []

    for videos, labels, vids, user_ids in loader:
        videos = videos.to(device, non_blocking=True)
        outputs = model(videos)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(1).cpu().numpy()

        for i in range(len(vids)):
            results.append({
                'video_id':         vids[i],
                'user_id':          user_ids[i],
                'true_label':       CLASS_NAMES[labels[i].item()],
                'predicted_label':  CLASS_NAMES[preds[i]],
                'correct':          bool(preds[i] == labels[i].item()),
                'probabilities': {
                    CLASS_NAMES[c]: float(probs[i][c]) for c in range(NUM_CLASSES)
                },
            })

    return results


# =>> ENTRY POINT

def parse_args():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(description='Export per-video predictions from a trained checkpoint')
    parser.add_argument('--videos_dir',  required=True)
    parser.add_argument('--frames_dir',  required=True)
    parser.add_argument('--csvs_dir',    required=True)
    parser.add_argument('--checkpoint',  required=True,
                        help='Path to best_model.pth saved during training')
    parser.add_argument('--output_json', required=True)
    parser.add_argument('--batch_size',  type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    return parser.parse_args()


def main():
    """Rebuild the exact same test split used during training, run inference, and save per-video results."""
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ---- rebuild the dataset exactly as train_random_3class.py did ----
    csv_files = glob.glob(os.path.join(args.csvs_dir, '**', '*.csv'), recursive=True)
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    df['reported_emotion'] = df['reported_emotion'].apply(
        lambda x: str(x).split(',')[0].strip() if pd.notna(x) else None)
    df['filename'] = df['local_path'].apply(
        lambda x: os.path.basename(str(x)) if pd.notna(x) else None)

    files_on_disk = set(os.listdir(args.videos_dir))
    df = df.drop_duplicates(subset='filename')
    df = df.dropna(subset=['filename', 'reported_emotion', 'user_id'])
    df = df[df['reported_emotion'].isin(VALID_EMOTIONS)]
    df = df[df['filename'].apply(lambda x: x in files_on_disk)].copy()
    df['valence'] = df['reported_emotion'].map(VALENCE_MAP)

    samples = [
        (r['filename'].replace('.webm', ''), VALENCE_TO_IDX[r['valence']], str(r['user_id']))
        for _, r in df.iterrows()
    ]
    labels = [s[1] for s in samples]

    # Same random_state as training, so this reproduces the identical
    # held-out test set rather than a different random split.
    _, test_samples = train_test_split(
        samples, test_size=0.2, random_state=42, stratify=labels
    )
    print(f'Test set: {len(test_samples)} videos')

    te_ds = FrameDataset(test_samples, args.frames_dir)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size,
                           shuffle=False, num_workers=args.num_workers)

    # ---- load model + checkpoint ----
    model = build_model().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state_dict)
    print('Checkpoint loaded.')

    # ---- run inference and save ----
    results = run_inference(model, te_loader, device)

    n_correct = sum(r['correct'] for r in results)
    print(f'Accuracy on test set: {n_correct}/{len(results)} ({100*n_correct/len(results):.2f}%)')

    output = {
        'experiment': 'Random 80/20 - 3 Valence Classes',
        'n_videos': len(results),
        'predictions': results,
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'Saved to {args.output_json}')


if __name__ == '__main__':
    main()
