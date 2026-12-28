"""
File: train_random_7class.py
Author: Alberto Cebreros
Date: 2026-09-01
Description:
    Fine-tunes S4D (Static-for-Dynamic ViT + Mixture-of-Adapter-Experts)
    on a random 80/20 stratified split of our custom video dataset, using
    all 7 basic emotion classes (Sadness, Happiness, Fear, Anger,
    Surprise, Disgust, Neutral).

    For samples with more than one reported emotion (e.g. "Neutral,
    Happiness"), this script keeps only the FIRST listed emotion as the
    label. This is the simplest possible labelling choice and is kept
    here mainly so results stay comparable with the earliest experiments
    in the project; the dual-head scripts (train_random_7class_
    multilabel.py) use a more principled priority-based scheme instead.

    Training uses a two-stage schedule (backbone frozen, then unfrozen)
    rather than fine-tuning everything from step one. Early on this
    project the model would consistently collapse to predicting a single
    majority class when the whole network was unfrozen immediately with a
    freshly-initialised head - warming the head up first against frozen
    features fixed that.
Usage:
    python train_random_7class.py \
        --videos_dir  /path/to/data/videos \
        --frames_dir  /path/to/data/frames \
        --csvs_dir    /path/to/data/csvs \
        --checkpoint  /path/to/S4D/finetune/checkpoints/pretrain/voxceleb2+AffectNet/vit_base_voxceleb2+affectnet_100.pt \
        --output_dir  /path/to/experiments/results/random_7class \
        --epochs      50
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
from sklearn.model_selection import train_test_split

# The S4D repo isn't an installable package, so it has to be added to the
# path manually before we can import from it.
sys.path.insert(0, '/path/to/S4D/finetune')
from timm.models import create_model
import s4d.videomae  # noqa: F401 - importing this registers the S4D model with timm


# =>> CONFIG

# Class order here is arbitrary but fixed, and matches every other
# experiment in this project so UAR/WAR/F1 numbers are directly
# comparable across scripts.
EMOTION_TO_IDX = {
    'Sadness':   0,
    'Happiness': 1,
    'Fear':      2,
    'Anger':     3,
    'Surprise':  4,
    'Disgust':   5,
    'Neutral':   6,
}
EMOTION_NAMES = ['Sadness', 'Happiness', 'Fear', 'Anger', 'Surprise', 'Disgust', 'Neutral']
NUM_CLASSES   = 7
NUM_FRAMES    = 16   # frames sampled per clip, matches S4D's pre-training setup
INPUT_SIZE    = 160  # S4D was pre-trained at 160x160, not the more common 224x224


# =>> FRAME EXTRACTION

def extract_frames(video_path, out_dir, fps=25, size=256):
    """
    Extract frames from a .webm video into a folder of JPGs using ffmpeg.

    Skips extraction entirely if the output folder already has files in
    it, which lets this be called on every video on every run without
    re-doing work that's already done.

    Args:
        video_path (str):
            Path to the source .webm video.
        out_dir (str):
            Folder to write extracted frames into (created if missing).
        fps (int):
            Frame extraction rate.
        size (int):
            Frames are resized to size x size on extraction. We extract
            larger than INPUT_SIZE and downsize later in the transform,
            which gives a bit of room for random-crop-style augmentation
            if that's ever added.

    Returns:
        bool:
            True if extraction succeeded (or was already done), False if
            ffmpeg returned a non-zero exit code.
    """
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

# Standard ImageNet-style normalisation isn't used here on purpose - S4D
# was pre-trained with a simple [-1, 1] normalisation (mean/std of 0.5),
# so we match that instead.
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
    """
    Reads pre-extracted JPG frames from disk and samples NUM_FRAMES of
    them evenly across each clip.

    This exists instead of using S4D's own VideoClsDatasetFrame because
    that class turned out to be fragile with our data (it would throw
    ZeroDivisionErrors and silently return empty batches on some clips).
    Reading frames directly with PIL is slower to write but a lot easier
    to debug when something's wrong with a particular video.
    """

    def __init__(self, samples, frames_dir, mode='train'):
        """
        Args:
            samples (list[tuple[str, int]]):
                (video_id, label_index) pairs. video_id must match a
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
            # This shouldn't happen once frame extraction has run
            # successfully, but returning zeros instead of crashing means
            # one bad video doesn't take down an entire training run.
            return torch.zeros(3, NUM_FRAMES, INPUT_SIZE, INPUT_SIZE), label

        # Evenly-spaced sampling across the clip, rather than e.g. always
        # taking the first 16 frames, so short and long clips both get
        # representative coverage.
        indices = np.linspace(0, len(frame_files) - 1, NUM_FRAMES, dtype=int)
        imgs = [self.transform(Image.open(os.path.join(folder, frame_files[i])).convert('RGB'))
                for i in indices]

        video = torch.stack(imgs)          # (T, C, H, W)
        video = video.permute(1, 0, 2, 3)  # -> (C, T, H, W), the shape S4D expects
        return video, label

    def get_labels(self):
        """Convenience accessor used for computing class distributions."""
        return [s[1] for s in self.samples]


# =>> MODEL

def build_model(checkpoint_path):
    """
    Build the S4D model (ViT-Base/16 + Mixture-of-Adapter-Experts) and
    load pre-trained weights into it.

    The checkpoint stores encoder weights under an 'encoder.' prefix
    (it also contains decoder / encoder_to_decoder weights that were
    only used during the original MAE-style pre-training). We strip the
    prefix and drop everything else so the remaining weights land on the
    matching backbone parameters. This step is easy to miss - without it,
    load_state_dict silently fails to load ~380 of the important layers
    (patch embedding, attention blocks, etc.) and the model effectively
    trains from a random initialisation instead of from the pre-trained
    checkpoint, while still reporting a "successful" load.

    Args:
        checkpoint_path (str):
            Path to the S4D pre-trained .pt checkpoint. If the path
            doesn't exist, the model is returned with random init instead
            (useful for quick smoke-testing the pipeline).

    Returns:
        torch.nn.Module:
            The S4D model with its classification head re-initialised
            for NUM_CLASSES outputs.
    """
    moe_config = {
        'type': 'moe_adapters',
        'layers': list(range(6, 12)),  # MoAE only replaces the LAST 6 ViT layers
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
        print(f'Loading checkpoint: {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        sd   = ckpt.get('model', ckpt.get('state_dict', ckpt))

        new_sd = {}
        for k, v in sd.items():
            if k.startswith('encoder.'):
                new_sd[k[len('encoder.'):]] = v
            # anything not under 'encoder.' (decoder, encoder_to_decoder)
            # is pre-training-only and gets dropped here on purpose

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        print(f'  Missing: {len(missing)} | Unexpected: {len(unexpected)}')
        print(f'  Missing keys sample: {missing[:3]}')

        # The checkpoint's head was trained for a different task
        # (VoxCeleb2/AffectNet), so it gets replaced rather than reused.
        model.head = nn.ModuleDict({
            'image': nn.Linear(model.embed_dim, NUM_CLASSES),
            'video': nn.Linear(model.embed_dim, NUM_CLASSES),
        })
        print(f'  Head re-initialised for {NUM_CLASSES} classes.')

    return model


# =>> METRICS

def compute_metrics(preds, labels):
    """
    Compute UAR, WAR, and both F1 variants for a set of predictions.

    Args:
        preds (list[int]):
            Predicted class indices.
        labels (list[int]):
            Ground-truth class indices.

    Returns:
        tuple[float, float, float, float]:
            (UAR, WAR, F1-weighted, F1-macro), all as percentages.
            Returns all zeros if preds is empty.
    """
    p, l = np.array(preds), np.array(labels)
    if len(p) == 0:
        return 0., 0., 0., 0.

    # WAR is just overall accuracy under a different name - kept as WAR
    # throughout to match how it's referred to in the DFER literature.
    war = (p == l).mean() * 100

    # UAR averages recall per class rather than per sample, so it isn't
    # dominated by whichever class happens to have the most videos.
    # Only classes actually present in this split are averaged over, so a
    # class with zero test samples doesn't distort the mean.
    present = np.unique(l)
    recalls = [(p[l == c] == c).mean() for c in present]
    uar = np.mean(recalls) * 100 if recalls else 0.

    f1w = f1_score(l, p, average='weighted', zero_division=0) * 100
    f1m = f1_score(l, p, average='macro',    zero_division=0) * 100

    return uar, war, f1w, f1m


def print_per_class(preds, labels):
    """Print recall and support for each emotion class, skipping classes with no test samples."""
    p, l = np.array(preds), np.array(labels)
    print(f'\n  {"Emotion":<12} {"Recall":>8} {"Support":>9}')
    print('  ' + '-' * 32)
    for c in range(NUM_CLASSES):
        m = l == c
        if m.sum() == 0:
            continue
        recall = (p[m] == c).mean() * 100
        print(f'  {EMOTION_NAMES[c]:<12} {recall:>7.1f}% {m.sum():>8}')


def get_aux_loss(model):
    """
    Fetch the MoAE router's load-balancing auxiliary loss.

    Small wrapper needed because when the model is wrapped in
    nn.DataParallel, the custom get_aux_loss() method has to be called
    through .module - DataParallel doesn't forward arbitrary method calls
    the way it forwards forward().
    """
    return (model.module.get_aux_loss() if hasattr(model, 'module')
            else model.get_aux_loss())


def set_backbone_trainable(model, trainable):
    """
    Freeze or unfreeze every backbone parameter except the classification
    head, which always stays trainable.

    Args:
        model (torch.nn.Module):
            The S4D model (optionally wrapped in DataParallel).
        trainable (bool):
            False during Stage 1 warm-up, True during Stage 2 fine-tuning.
    """
    base = model.module if hasattr(model, 'module') else model
    for name, param in base.named_parameters():
        if name.startswith('head.'):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


# =>> TRAINING LOOP

def train_epoch(model, loader, optimizer, criterion, device, use_aux_loss=True):
    """
    Run one training epoch.

    Args:
        use_aux_loss (bool):
            Whether to add the MoAE router's load-balancing loss to the
            main classification loss. Turned off during Stage 1 because
            the router experts are frozen along with the rest of the
            backbone at that point, so there's nothing for that loss term
            to actually train.

    Returns:
        tuple[float, float, float]:
            (average loss, train UAR, train WAR) for this epoch.
    """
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

        # Gradient clipping here isn't optional in practice - without it,
        # a handful of batches early in Stage 2 would occasionally produce
        # loss spikes large enough to destabilise the whole run.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    uar, war, _, _ = compute_metrics(all_preds, all_labels)
    return total_loss / len(loader), uar, war


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    """
    Run one evaluation pass over the test set.

    Returns:
        tuple:
            (average loss, UAR, WAR, F1-weighted, F1-macro, preds, labels)
            preds/labels are returned so the caller can decide whether
            this epoch's model is worth checkpointing and can print a
            per-class breakdown for it.
    """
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


# =>> MAIN TRAINING FUNCTION

def run_random_split(df, args, device):
    """
    Split the dataset 80/20, then run the two-stage fine-tuning schedule
    and track the best checkpoint by UAR (ties broken by F1-macro, then WAR).

    Args:
        df (pandas.DataFrame):
            Filtered dataframe with one row per usable video, containing
            at least 'filename' and 'reported_emotion' columns.
        args (argparse.Namespace):
            Parsed command-line arguments.
        device (torch.device):
            cuda or cpu.
    """
    print(f'\nRandom 80/20 Split - {NUM_CLASSES} Classes')
    print(f'Classes: {EMOTION_NAMES}')
    print(f'Total samples: {len(df)}')
    print('=' * 60)

    samples = [
        (r['filename'].replace('.webm', ''), EMOTION_TO_IDX[r['reported_emotion']])
        for _, r in df.iterrows()
    ]
    labels = [s[1] for s in samples]

    # Stratified so the 80/20 split preserves the overall class balance -
    # otherwise a rare class like Disgust could end up with zero test
    # samples purely by chance.
    train_samples, test_samples = train_test_split(
        samples, test_size=0.2, random_state=42, stratify=labels
    )
    print(f'Train: {len(train_samples)} | Test: {len(test_samples)}')

    tr_ds = FrameDataset(train_samples, args.frames_dir, mode='train')
    te_ds = FrameDataset(test_samples,  args.frames_dir, mode='test')

    tr_labels    = tr_ds.get_labels()
    class_counts = np.bincount(tr_labels, minlength=NUM_CLASSES)
    print('\nTrain class distribution:')
    for name, count in zip(EMOTION_NAMES, class_counts):
        print(f'  {name:<12}: {count}')

    # Plain shuffled batches, no weighted sampler. An earlier version of
    # this script used a WeightedRandomSampler to compensate for class
    # imbalance, but that ended up over-representing the rarest classes
    # so heavily that the model just learned to predict them constantly -
    # the fix that actually worked was simpler: ordinary shuffling plus
    # the two-stage schedule below.
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size,
                           shuffle=True, num_workers=args.num_workers, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size,
                           shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.checkpoint).to(device)

    if torch.cuda.device_count() > 1:
        print(f'\nUsing {torch.cuda.device_count()} GPUs.')
        model = nn.DataParallel(model)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params/1e6:.1f}M')

    criterion = nn.CrossEntropyLoss()

    best_uar, best_f1m, best_war = -1., -1., -1.
    best_p, best_l = [], []
    history = []
    os.makedirs(args.output_dir, exist_ok=True)

    def maybe_save_best(vu, vw, f1m, f1w, p, l, ep, stage):
        """
        Update and checkpoint the best model seen so far.

        UAR is the primary metric because it's what the rest of the
        project's results are compared on, but ties on UAR (which happen
        more than you'd expect with small test sets) are broken by
        F1-macro and then WAR, so a trivial single-class solution that
        happens to match the best UAR by chance doesn't get kept over a
        model that's actually distinguishing more classes.
        """
        nonlocal best_uar, best_f1m, best_war, best_p, best_l
        is_better = (
            vu > best_uar + 1e-12 or
            (abs(vu - best_uar) <= 1e-12 and f1m > best_f1m + 1e-12) or
            (abs(vu - best_uar) <= 1e-12 and
             abs(f1m - best_f1m) <= 1e-12 and vw > best_war + 1e-12)
        )
        if is_better:
            best_uar, best_f1m, best_war = vu, f1m, vw
            best_p, best_l = list(p), list(l)
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save({
                'epoch': ep, 'stage': stage,
                'model_state_dict': state_dict,
                'uar': vu, 'war': vw, 'f1_macro': f1m, 'f1_weighted': f1w,
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f'  New best model saved '
                  f'(UAR: {best_uar:.2f}%, F1-M: {best_f1m:.2f}%, WAR: {best_war:.2f}%)')
            print_per_class(best_p, best_l)

    # ---- Stage 1: freeze backbone, train head only ----
    # Giving the freshly-initialised head a few epochs to calibrate
    # against the frozen, already-good backbone features - before
    # unfreezing everything - is what stopped the model collapsing to
    # predicting a single class from epoch 1.
    print(f'\n{"=" * 60}')
    print(f'STAGE 1 - Head-only warm-up ({args.warmup_epochs} epochs, lr={args.warmup_lr})')
    print('=' * 60)

    set_backbone_trainable(model, trainable=False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable params in Stage 1: {sum(p.numel() for p in head_params)/1e6:.2f}M')

    opt1 = torch.optim.AdamW(head_params, lr=args.warmup_lr, weight_decay=0.05)

    global_ep = 0
    for ep in range(1, args.warmup_epochs + 1):
        global_ep += 1
        t0 = time.time()
        tl, tu, tw = train_epoch(model, tr_loader, opt1, criterion, device, use_aux_loss=False)
        vl, vu, vw, f1w, f1m, p, l = eval_epoch(model, te_loader, criterion, device)
        elapsed = time.time() - t0

        print(f'[S1] Epoch {ep:3d}/{args.warmup_epochs} ({elapsed:.0f}s) | '
              f'Train UAR: {tu:.2f}% | Test UAR: {vu:.2f}% WAR: {vw:.2f}% '
              f'F1-M: {f1m:.2f}% F1-W: {f1w:.2f}%')

        # Watching how predictions are distributed across classes, not
        # just the aggregate metrics, is what actually made the
        # single-class-collapse problem visible in the first place - a
        # 45% WAR can look fine on paper while the model is silently only
        # ever predicting "Happiness".
        pred_counts = np.bincount(np.asarray(p, dtype=int), minlength=NUM_CLASSES)
        pred_dist = ', '.join(f'{EMOTION_NAMES[i]}={int(pred_counts[i])}' for i in range(NUM_CLASSES))
        print(f'  Predictions: {pred_dist}')

        maybe_save_best(vu, vw, f1m, f1w, p, l, global_ep, stage=1)

        history.append({
            'epoch': global_ep, 'stage': 1,
            'train_uar': tu, 'train_war': tw,
            'test_uar': vu, 'test_war': vw,
            'test_f1_macro': f1m, 'test_f1_weighted': f1w,
        })
        with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    # ---- Stage 2: unfreeze everything, full fine-tuning ----
    print(f'\n{"=" * 60}')
    print(f'STAGE 2 - Full fine-tuning ({args.epochs} epochs, lr={args.lr})')
    print('=' * 60)

    set_backbone_trainable(model, trainable=True)
    all_params = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable params in Stage 2: {sum(p.numel() for p in all_params)/1e6:.2f}M')

    opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              betas=(0.9, 0.999), weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs, eta_min=1e-7)

    for ep in range(1, args.epochs + 1):
        global_ep += 1
        t0 = time.time()
        tl, tu, tw = train_epoch(model, tr_loader, opt2, criterion, device, use_aux_loss=True)
        vl, vu, vw, f1w, f1m, p, l = eval_epoch(model, te_loader, criterion, device)
        sch.step()
        elapsed = time.time() - t0

        print(f'[S2] Epoch {ep:3d}/{args.epochs} ({elapsed:.0f}s) | '
              f'Train UAR: {tu:.2f}% | Test UAR: {vu:.2f}% WAR: {vw:.2f}% '
              f'F1-M: {f1m:.2f}% F1-W: {f1w:.2f}%')

        pred_counts = np.bincount(np.asarray(p, dtype=int), minlength=NUM_CLASSES)
        pred_dist = ', '.join(f'{EMOTION_NAMES[i]}={int(pred_counts[i])}' for i in range(NUM_CLASSES))
        print(f'  Predictions: {pred_dist}')

        maybe_save_best(vu, vw, f1m, f1w, p, l, global_ep, stage=2)

        history.append({
            'epoch': global_ep, 'stage': 2,
            'train_uar': tu, 'train_war': tw,
            'test_uar': vu, 'test_war': vw,
            'test_f1_macro': f1m, 'test_f1_weighted': f1w,
        })
        with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    # ---- wrap-up ----
    _, bw, bf1w, bf1m = compute_metrics(best_p, best_l)
    print('\n' + '=' * 60)
    print('TRAINING COMPLETE')
    print('=' * 60)
    print(f'Best UAR:         {best_uar:.2f}%')
    print(f'Best WAR:         {bw:.2f}%')
    print(f'Best F1-Macro:    {bf1m:.2f}%')
    print(f'Best F1-Weighted: {bf1w:.2f}%')
    print_per_class(best_p, best_l)

    with open(os.path.join(args.output_dir, 'final_results.json'), 'w') as f:
        json.dump({
            'experiment': 'Random 80/20 - 7 Classes (2-stage fine-tuning)',
            'n_train': len(train_samples),
            'n_test':  len(test_samples),
            'warmup_epochs': args.warmup_epochs,
            'finetune_epochs': args.epochs,
            'best_uar': float(best_uar),
            'best_war': float(bw),
            'best_f1_macro':    float(bf1m),
            'best_f1_weighted': float(bf1w),
        }, f, indent=2)
    print(f'\nResults saved to {args.output_dir}/')


# =>> ENTRY POINT

def parse_args():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(description='S4D fine-tuning - Random 80/20 split, 7 classes')
    parser.add_argument('--videos_dir',  required=True,
                        help='Directory containing the source .webm videos')
    parser.add_argument('--frames_dir',  default='/path/to/data/frames',
                        help='Directory to write/read extracted frames')
    parser.add_argument('--csvs_dir',    required=True,
                        help='Directory containing video_index CSVs (searched recursively)')
    parser.add_argument('--checkpoint',  required=True,
                        help='Path to the S4D pre-trained checkpoint (.pt)')
    parser.add_argument('--output_dir',  default='/path/to/experiments/results/random_7class')
    parser.add_argument('--epochs',        type=int,   default=50,
                        help='Number of Stage 2 (full fine-tune) epochs')
    parser.add_argument('--warmup_epochs', type=int,   default=8,
                        help='Number of Stage 1 (head-only) epochs')
    parser.add_argument('--warmup_lr',     type=float, default=1e-3,
                        help='Stage 1 learning rate (head only)')
    parser.add_argument('--batch_size',  type=int,   default=16,
                        help='Per-GPU batch size (use 8 on 8GB GPUs like the RTX 2080)')
    parser.add_argument('--lr',          type=float, default=5e-5,
                        help='Stage 2 learning rate (full network)')
    parser.add_argument('--num_workers', type=int,   default=4)
    return parser.parse_args()


def main():
    """
    Load and filter the dataset, extract frames if needed, then hand off
    to run_random_split() for training.
    """
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)

    # Grid Engine jobs sometimes start with CUDA_VISIBLE_DEVICES unset or
    # set to -1, which silently disables all GPUs - this catches that
    # case rather than letting the job run on CPU for hours before anyone
    # notices.
    if 'CUDA_VISIBLE_DEVICES' not in os.environ or os.environ['CUDA_VISIBLE_DEVICES'] == '-1':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPUs available: {torch.cuda.device_count()}')
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')

    # Annotation CSVs may live in nested sub-folders, so this searches
    # recursively rather than only globbing the top-level directory.
    csv_files = glob.glob(os.path.join(args.csvs_dir, '**', '*.csv'), recursive=True)
    print(f'\nCSVs found: {len(csv_files)}')
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    # Some rows have multiple comma-separated emotions (e.g.
    # "Happiness,Neutral") because the labelling UI allowed multiple
    # selections. This script keeps only the first one listed - see the
    # module docstring for why that's a limitation worth knowing about.
    df['reported_emotion'] = df['reported_emotion'].apply(
        lambda x: str(x).split(',')[0].strip() if pd.notna(x) else None)

    df['filename'] = df['local_path'].apply(
        lambda x: os.path.basename(str(x)) if pd.notna(x) else None)

    files_on_disk = set(os.listdir(args.videos_dir))
    df = df.drop_duplicates(subset='filename')
    df = df.dropna(subset=['filename', 'reported_emotion', 'user_id'])
    df = df[df['reported_emotion'].isin(EMOTION_TO_IDX)]
    df = df[df['filename'].apply(lambda x: x in files_on_disk)].copy()

    print(f'Valid samples: {len(df)} | Users: {df["user_id"].nunique()}')
    print('\nClass distribution:')
    print(df['reported_emotion'].value_counts().to_string())

    from tqdm import tqdm
    print('\nExtracting frames (skips if already done)...')
    for _, row in tqdm(df.iterrows(), total=len(df)):
        extract_frames(
            os.path.join(args.videos_dir, row['filename']),
            os.path.join(args.frames_dir, row['filename'].replace('.webm', ''))
        )
    print('Frames ready.')

    run_random_split(df, args, device)


if __name__ == '__main__':
    main()
