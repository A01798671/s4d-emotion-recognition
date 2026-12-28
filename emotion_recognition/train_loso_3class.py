"""
File: train_loso_3class.py
Author: Alberto Cebreros
Date: 2026-09-01
Description:
    Runs Leave-One-Subject-Out (LOSO) cross-validation with S4D
    (Static-for-Dynamic ViT + Mixture-of-Adapter-Experts) on a custom
    video dataset, using 3 valence classes instead of individual
    emotions. Each of the 7 basic emotions is mapped onto one of these 3
    categories before training:
        Positive: Happiness
        Neutral:  Neutral, Surprise
        Negative: Sadness, Fear, Anger, Disgust
    Each fold holds out one subject entirely as the test set and trains
    on everyone else, so the model is always evaluated on a person it
    has never seen. With N subjects this produces N folds and a fresh
    model is trained from the pre-trained checkpoint for each one.
    For samples with more than one reported emotion (e.g. "Neutral,
    Happiness"), only the FIRST listed emotion is used, then mapped to
    its valence class.
    Each fold uses a two-stage fine-tuning schedule: the backbone is
    frozen for a short head-only warm-up, then unfrozen for the main
    training run. Unfreezing everything from epoch 1 tended to make the
    model collapse onto predicting a single class.
Usage:
    python train_loso_3class.py \
        --videos_dir  /path/to/videos \
        --frames_dir  /path/to/frames_cache \
        --csvs_dir    /path/to/csv_annotations \
        --checkpoint  /path/to/s4d_pretrained_checkpoint.pt \
        --output_dir  /path/to/results \
        --epochs      30
Dependencies:
    - Python 3.9
    - pandas
    - numpy
    - scikit-learn
    - torch, torchvision
    - timm (for the S4D model registry)
    - Pillow
    - tqdm
"""

import os
import sys
import json
import time
import argparse
import glob
import subprocess

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import f1_score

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


# =>> FRAME EXTRACTION

def extract_frames(video_path, out_dir, fps=25, size=256):
    """Extract frames from a .webm video into a folder of JPGs using ffmpeg. Skips if already done."""
    os.makedirs(out_dir, exist_ok=True)
    if len(os.listdir(out_dir)) > 0:
        return True

    cmd = ['ffmpeg', '-i', video_path,
           '-vf', f'fps={fps},scale={size}:{size}',
           '-q:v', '2',
           os.path.join(out_dir, 'frame_%05d.jpg'),
           '-loglevel', 'error']
    return subprocess.run(cmd, capture_output=True).returncode == 0


# =>> DATASET

T_train = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

T_test = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


class FrameDataset(Dataset):
    """Reads pre-extracted JPG frames from disk and samples NUM_FRAMES of them evenly per clip."""

    def __init__(self, samples, frames_dir, mode='train'):
        """
        Args:
            samples (list[tuple[str, int]]):
                (video_id, valence_index) pairs. video_id must match a
                sub-folder name inside frames_dir.
            frames_dir (str):
                Root directory containing one sub-folder of frames per video.
            mode (str):
                'train' applies data augmentation, anything else does not.
        """
        self.samples    = samples
        self.frames_dir = frames_dir
        self.transform  = T_train if mode == 'train' else T_test

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid, label = self.samples[idx]
        folder = os.path.join(self.frames_dir, vid)

        frame_files = sorted([f for f in os.listdir(folder) if f.endswith('.jpg')])
        if not frame_files:
            return torch.zeros(3, NUM_FRAMES, INPUT_SIZE, INPUT_SIZE), label

        indices = np.linspace(0, len(frame_files) - 1, NUM_FRAMES, dtype=int)
        imgs = [self.transform(Image.open(os.path.join(folder, frame_files[i])).convert('RGB'))
                for i in indices]

        video = torch.stack(imgs)
        video = video.permute(1, 0, 2, 3)  # -> (C, T, H, W), the shape S4D expects
        return video, label

    def get_labels(self):
        return [s[1] for s in self.samples]


# =>> MODEL

def build_model(checkpoint_path):
    """
    Build the S4D model and load pre-trained weights into it.

    The checkpoint stores encoder weights under an 'encoder.' prefix
    (it also contains decoder weights only used for pre-training). We
    strip the prefix and drop everything else. Skipping this silently
    fails to load the important layers and the model ends up training
    from a near-random init instead.

    Args:
        checkpoint_path (str):
            Path to the S4D pre-trained .pt checkpoint.

    Returns:
        torch.nn.Module:
            The S4D model with a fresh classification head for NUM_CLASSES (3).
    """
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

    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        sd   = ckpt.get('model', ckpt.get('state_dict', ckpt))

        new_sd = {}
        for k, v in sd.items():
            if k.startswith('encoder.'):
                new_sd[k[len('encoder.'):]] = v

        model.load_state_dict(new_sd, strict=False)

        model.head = nn.ModuleDict({
            'image': nn.Linear(model.embed_dim, NUM_CLASSES),
            'video': nn.Linear(model.embed_dim, NUM_CLASSES),
        })

    return model


# =>> METRICS

def compute_metrics(preds, labels):
    """
    Compute UAR, WAR, and both F1 variants.

    UAR is only averaged over classes actually present in the fold, since
    a held-out subject's videos won't necessarily cover all 3 valence
    categories.

    Args:
        preds (list[int]): Predicted valence-class indices.
        labels (list[int]): Ground-truth valence-class indices.

    Returns:
        tuple[float, float, float, float]: (UAR, WAR, F1-weighted, F1-macro), as percentages.
    """
    p, l = np.array(preds), np.array(labels)
    if len(p) == 0:
        return 0., 0., 0., 0.

    war = (p == l).mean() * 100

    present = np.unique(l)
    recalls = [(p[l == c] == c).mean() for c in present]
    uar = np.mean(recalls) * 100 if recalls else 0.

    f1w = f1_score(l, p, average='weighted', zero_division=0) * 100
    f1m = f1_score(l, p, average='macro',    zero_division=0) * 100

    return uar, war, f1w, f1m


def print_per_class(preds, labels):
    """Print recall and support for each valence class, skipping classes with no test samples."""
    p, l = np.array(preds), np.array(labels)
    print(f'\n  {"Class":<12} {"Recall":>8} {"Support":>9}')
    print('  ' + '-' * 32)
    for c in range(NUM_CLASSES):
        m = l == c
        if m.sum() == 0:
            continue
        recall = (p[m] == c).mean() * 100
        print(f'  {CLASS_NAMES[c]:<12} {recall:>7.1f}% {m.sum():>8}')


def get_aux_loss(model):
    """Fetch the MoAE router's load-balancing auxiliary loss (handles DataParallel wrapping)."""
    return (model.module.get_aux_loss() if hasattr(model, 'module')
            else model.get_aux_loss())


def set_backbone_trainable(model, trainable):
    """Freeze or unfreeze every backbone parameter except the classification head."""
    base = model.module if hasattr(model, 'module') else model
    for name, param in base.named_parameters():
        if name.startswith('head.'):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


# =>> TRAINING LOOP

def train_epoch(model, loader, optimizer, criterion, device, use_aux_loss=True):
    """Run one training epoch. use_aux_loss is turned off while the backbone is frozen."""
    model.train()
    total_loss, all_preds, all_labels = 0, [], []

    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)

        if use_aux_loss:
            aux_loss = get_aux_loss(model).to(device)
            (loss + 0.01 * aux_loss).backward()
        else:
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    uar, war, _, _ = compute_metrics(all_preds, all_labels)
    return total_loss / len(loader), uar, war


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    """Run one evaluation pass over the held-out subject's test set."""
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []

    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(videos)
        total_loss += criterion(outputs, labels).item()
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    uar, war, f1w, f1m = compute_metrics(all_preds, all_labels)
    return total_loss / max(len(loader), 1), uar, war, f1w, f1m, all_preds, all_labels


# =>> LOSO LOOP

def run_loso(df, args, device):
    """
    Run one fold per subject: hold that subject out as the test set,
    train on everyone else with the two-stage schedule, then aggregate
    results across all folds.

    Args:
        df (pandas.DataFrame):
            Filtered dataframe with 'filename', 'valence', and 'user_id'
            columns.
        args (argparse.Namespace):
            Parsed command-line arguments.
        device (torch.device):
            cuda or cpu.
    """
    users = sorted(df['user_id'].unique())
    print(f'\nLOSO: {len(users)} folds (one per subject)')
    print(f'Classes: {CLASS_NAMES}')
    print(f'Mapping: {VALENCE_MAP}')
    print('=' * 60)

    fold_results    = []
    all_fold_preds  = []
    all_fold_labels = []

    for fi, test_user in enumerate(users):
        print(f'\n{"=" * 60}')
        print(f'FOLD {fi+1}/{len(users)} - Test subject: {test_user[:12]}...')

        train_df = df[df['user_id'] != test_user]
        test_df  = df[df['user_id'] == test_user]

        print(f'Train: {len(train_df)} | Test: {len(test_df)}')
        print(f'Test valence: {test_df["valence"].value_counts().to_dict()}')

        if len(test_df) < 2:
            print('Skipping - too few test samples')
            continue

        tr_samples = [
            (r['filename'].replace('.webm', ''), VALENCE_TO_IDX[r['valence']])
            for _, r in train_df.iterrows()
        ]
        te_samples = [
            (r['filename'].replace('.webm', ''), VALENCE_TO_IDX[r['valence']])
            for _, r in test_df.iterrows()
        ]

        tr_ds = FrameDataset(tr_samples, args.frames_dir, mode='train')
        te_ds = FrameDataset(te_samples, args.frames_dir, mode='test')

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size,
                               shuffle=True, num_workers=args.num_workers, pin_memory=True)
        te_loader = DataLoader(te_ds, batch_size=args.batch_size,
                               shuffle=False, num_workers=args.num_workers, pin_memory=True)

        model = build_model(args.checkpoint).to(device)
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)

        criterion = nn.CrossEntropyLoss()

        fold_dir = os.path.join(args.output_dir, f'fold_{fi+1}')
        os.makedirs(fold_dir, exist_ok=True)

        best_uar, best_p, best_l = 0., [], []

        set_backbone_trainable(model, trainable=False)
        head_params = [p for p in model.parameters() if p.requires_grad]
        opt1 = torch.optim.AdamW(head_params, lr=args.warmup_lr, weight_decay=0.05)

        for ep in range(1, args.warmup_epochs + 1):
            t0 = time.time()
            tl, tu, tw = train_epoch(model, tr_loader, opt1, criterion, device, use_aux_loss=False)
            vl, vu, vw, f1w, f1m, p, l = eval_epoch(model, te_loader, criterion, device)
            print(f'  [S1] Ep {ep:2d}/{args.warmup_epochs} ({time.time()-t0:.0f}s) | '
                  f'Train UAR: {tu:.1f}% | Test UAR: {vu:.1f}% WAR: {vw:.1f}% '
                  f'F1-M: {f1m:.1f}% F1-W: {f1w:.1f}%')
            if vu > best_uar:
                best_uar, best_p, best_l = vu, p, l
                state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                torch.save(state_dict, os.path.join(fold_dir, 'best_model.pth'))

        set_backbone_trainable(model, trainable=True)
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.999), weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs, eta_min=1e-7)

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            tl, tu, tw = train_epoch(model, tr_loader, opt2, criterion, device, use_aux_loss=True)
            vl, vu, vw, f1w, f1m, p, l = eval_epoch(model, te_loader, criterion, device)
            sch.step()
            print(f'  [S2] Ep {ep:2d}/{args.epochs} ({time.time()-t0:.0f}s) | '
                  f'Train UAR: {tu:.1f}% | Test UAR: {vu:.1f}% WAR: {vw:.1f}% '
                  f'F1-M: {f1m:.1f}% F1-W: {f1w:.1f}%')
            if vu > best_uar:
                best_uar, best_p, best_l = vu, p, l
                state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                torch.save(state_dict, os.path.join(fold_dir, 'best_model.pth'))

        _, bw, bf1w, bf1m = compute_metrics(best_p, best_l)
        print(f'\n  Fold {fi+1} BEST - UAR: {best_uar:.2f}% | WAR: {bw:.2f}% | '
              f'F1-M: {bf1m:.2f}% | F1-W: {bf1w:.2f}%')
        print_per_class(best_p, best_l)

        fold_results.append({
            'fold': fi+1, 'test_user': test_user, 'n_test': len(test_df),
            'uar': best_uar, 'war': bw, 'f1_weighted': bf1w, 'f1_macro': bf1m
        })
        all_fold_preds.extend(best_p)
        all_fold_labels.extend(best_l)

        with open(os.path.join(args.output_dir, 'loso_results.json'), 'w') as f:
            json.dump(fold_results, f, indent=2)

        del model
        torch.cuda.empty_cache()

    print('\n' + '=' * 60)
    print('LOSO COMPLETE - SUMMARY')
    print('=' * 60)
    print(f'\n{"Fold":<6} {"User":<15} {"N":>4} {"UAR":>8} {"WAR":>8} {"F1-M":>8} {"F1-W":>8}')
    print('-' * 58)
    for r in fold_results:
        print(f'{r["fold"]:<6} {r["test_user"][:12]:<15} {r["n_test"]:>4} '
              f'{r["uar"]:>7.2f}% {r["war"]:>7.2f}% '
              f'{r["f1_macro"]:>7.2f}% {r["f1_weighted"]:>7.2f}%')

    uars = [r['uar'] for r in fold_results]
    wars = [r['war'] for r in fold_results]
    f1ms = [r['f1_macro'] for r in fold_results]
    f1ws = [r['f1_weighted'] for r in fold_results]

    print('-' * 58)
    print(f'{"Mean":<22} {np.mean(uars):>7.2f}% {np.mean(wars):>7.2f}% '
          f'{np.mean(f1ms):>7.2f}% {np.mean(f1ws):>7.2f}%')
    print(f'{"Std":<22}  +/-{np.std(uars):>6.2f}%  +/-{np.std(wars):>6.2f}% '
          f' +/-{np.std(f1ms):>6.2f}%  +/-{np.std(f1ws):>6.2f}%')

    if all_fold_preds:
        ov_uar, ov_war, ov_f1w, ov_f1m = compute_metrics(all_fold_preds, all_fold_labels)
        print('\n--- OVERALL (pooled across all folds) ---')
        print(f'UAR:         {ov_uar:.2f}%')
        print(f'WAR:         {ov_war:.2f}%')
        print(f'F1-Macro:    {ov_f1m:.2f}%')
        print(f'F1-Weighted: {ov_f1w:.2f}%')
        print_per_class(all_fold_preds, all_fold_labels)

    with open(os.path.join(args.output_dir, 'loso_results.json'), 'w') as f:
        json.dump({
            'experiment': 'LOSO - 3 Valence Classes (2-stage fine-tuning)',
            'class_mapping': VALENCE_MAP,
            'n_folds': len(fold_results),
            'fold_results': fold_results,
            'mean_uar':  float(np.mean(uars)), 'std_uar':  float(np.std(uars)),
            'mean_war':  float(np.mean(wars)), 'std_war':  float(np.std(wars)),
            'mean_f1_macro':    float(np.mean(f1ms)), 'std_f1_macro':    float(np.std(f1ms)),
            'mean_f1_weighted': float(np.mean(f1ws)), 'std_f1_weighted': float(np.std(f1ws)),
            'overall_uar': float(ov_uar) if all_fold_preds else None,
            'overall_war': float(ov_war) if all_fold_preds else None,
            'overall_f1_macro':    float(ov_f1m) if all_fold_preds else None,
            'overall_f1_weighted': float(ov_f1w) if all_fold_preds else None,
        }, f, indent=2)
    print(f'\nResults saved to {args.output_dir}/loso_results.json')


# =>> ENTRY POINT

def parse_args():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(description='S4D LOSO cross-validation - 3 valence classes')
    parser.add_argument('--videos_dir',  required=True)
    parser.add_argument('--frames_dir',  default='/path/to/data/frames')
    parser.add_argument('--csvs_dir',    required=True)
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--output_dir',  default='/path/to/experiments/results/loso_3class')
    parser.add_argument('--epochs',        type=int,   default=30,
                        help='Number of full-fine-tuning epochs per fold')
    parser.add_argument('--warmup_epochs', type=int,   default=5,
                        help='Number of head-only warm-up epochs per fold')
    parser.add_argument('--warmup_lr',     type=float, default=1e-3)
    parser.add_argument('--batch_size',  type=int,   default=16)
    parser.add_argument('--lr',          type=float, default=5e-5)
    parser.add_argument('--num_workers', type=int,   default=4)
    return parser.parse_args()


def main():
    """Load and filter the dataset, map each reported emotion onto a valence class, extract frames if needed, then run LOSO cross-validation."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)

    if 'CUDA_VISIBLE_DEVICES' not in os.environ or os.environ['CUDA_VISIBLE_DEVICES'] == '-1':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPUs: {torch.cuda.device_count()}')
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')

    csv_files = glob.glob(os.path.join(args.csvs_dir, '**', '*.csv'), recursive=True)
    print(f'\nCSVs found: {len(csv_files)}')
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

    print(f'Valid samples: {len(df)} | Users: {df["user_id"].nunique()}')
    print('\nValence distribution:')
    print(df['valence'].value_counts().to_string())
    print('\nVideos per user:')
    print(df['user_id'].value_counts().to_string())

    from tqdm import tqdm
    print('\nExtracting frames (skips if already done)...')
    for _, row in tqdm(df.iterrows(), total=len(df)):
        extract_frames(
            os.path.join(args.videos_dir, row['filename']),
            os.path.join(args.frames_dir, row['filename'].replace('.webm', ''))
        )
    print('Frames ready.')

    run_loso(df, args, device)


if __name__ == '__main__':
    main()
