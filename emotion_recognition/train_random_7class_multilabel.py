"""
File: train_random_7class_multilabel.py
Author: Alberto Cebreros
Date: 2026-09-01
Description:
    Fine-tunes S4D (Static-for-Dynamic ViT + Mixture-of-Adapter-Experts)
    on a random 80/20 stratified split of a custom video dataset, using
    all 7 basic emotion classes, with explicit support for multi-labelled
    samples (e.g. "Neutral,Happiness") instead of discarding the extra
    label.
    Two signals are derived from each sample's emotion tag:
        - Dominant label: fixed priority order, negatives (Anger,
          Disgust, Fear, Sadness) > Surprise > Happiness > Neutral.
          Neutral is lowest priority since in self-report it tends to be
          the default answer, so anything reported alongside it is the
          more informative signal. Feeds the main classification head.
        - Multi-label vector: 7-dim binary vector, alphabetical class
          order (Anger, Disgust, Fear, Happiness, Neutral, Sadness,
          Surprise). Feeds an auxiliary head and the flexible-accuracy
          metric below.
    Multi-labelled samples are kept as a single sample carrying both
    signals, rather than duplicated into two samples, to avoid the same
    clip leaking across a train/test split.
    The model has two classification heads on top of the shared S4D
    backbone:
        - Main head: 7-way softmax, trained on the dominant label with
          cross-entropy.
        - Aux head:  7 independent sigmoid outputs, trained on the
          multi-label vector with binary cross-entropy.
    Total loss = CE(main) + aux_weight * BCE(aux).
    In addition to standard UAR / WAR / F1 on the dominant label, this
    script reports flexible accuracy: the fraction of samples where the
    main head's prediction matches ANY emotion present in the ground-truth
    multi-label vector, not just the dominant one.
    Training runs in two stages: the backbone is frozen for a short
    head-only warm-up, then unfrozen for the main training run.
    Unfreezing everything from epoch 1 tended to make the model collapse
    onto predicting a single class.
Usage:
    python train_random_7class_multilabel.py \
        --videos_dir  /path/to/videos \
        --frames_dir  /path/to/frames_cache \
        --csvs_dir    /path/to/csv_annotations \
        --checkpoint  /path/to/s4d_pretrained_checkpoint.pt \
        --output_dir  /path/to/results \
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

sys.path.insert(0, '/path/to/S4D/finetune')
from timm.models import create_model
import s4d.videomae  # noqa: F401 - importing this registers the S4D model with timm


# =>> CONFIG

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

# Multi-label vector order is alphabetical and independent of the main
# head's class order above - it only affects the auxiliary head's outputs.
VECTOR_ORDER = sorted(EMOTION_TO_IDX.keys())

PRIORITY_ORDER = ['Anger', 'Disgust', 'Fear', 'Sadness', 'Surprise', 'Happiness', 'Neutral']
PRIORITY_RANK  = {e: i for i, e in enumerate(PRIORITY_ORDER)}

NUM_CLASSES = 7
NUM_FRAMES  = 16
INPUT_SIZE  = 160


def get_dominant_label(emotion_string):
    """Pick the highest-priority emotion from a (possibly multi-labelled) tag string."""
    labels = [e.strip() for e in str(emotion_string).split(',')]
    return min(labels, key=lambda x: PRIORITY_RANK.get(x, 999))


def get_multilabel_vector(emotion_string):
    """Build the 7-dim binary multi-label vector, alphabetical class order."""
    labels = set(e.strip() for e in str(emotion_string).split(','))
    return [1. if e in labels else 0. for e in VECTOR_ORDER]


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
            samples (list[tuple[str, int, list[float]]]):
                (video_id, dominant_label_index, multilabel_vector) triples.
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
        vid, dom_label, ml_vector = self.samples[idx]
        folder = os.path.join(self.frames_dir, vid)

        frame_files = sorted([f for f in os.listdir(folder) if f.endswith('.jpg')])
        if not frame_files:
            video = torch.zeros(3, NUM_FRAMES, INPUT_SIZE, INPUT_SIZE)
        else:
            indices = np.linspace(0, len(frame_files) - 1, NUM_FRAMES, dtype=int)
            imgs = [self.transform(Image.open(os.path.join(folder, frame_files[i])).convert('RGB'))
                    for i in indices]
            video = torch.stack(imgs).permute(1, 0, 2, 3)  # -> (C, T, H, W)

        return video, dom_label, torch.tensor(ml_vector, dtype=torch.float32)

    def get_labels(self):
        return [s[1] for s in self.samples]


# =>> MODEL

class DualHeadS4D(nn.Module):
    """
    Wraps the S4D backbone with two heads reading the same pooled feature:
        - main_head: 7-way softmax classification (dominant label)
        - aux_head:  7 independent sigmoid outputs (multi-label vector)
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone  = backbone
        embed_dim      = backbone.embed_dim
        self.main_head = nn.Linear(embed_dim, NUM_CLASSES)
        self.aux_head  = nn.Linear(embed_dim, NUM_CLASSES)
        self.backbone.head = nn.Identity()  # we read pooled features directly instead

    def forward(self, x):
        feats = self.backbone.forward_features(x)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        return self.main_head(feats), self.aux_head(feats)

    def get_aux_loss(self):
        return self.backbone.get_aux_loss()


def build_model(checkpoint_path):
    """
    Build the S4D backbone, load pre-trained weights into it, then wrap
    it in DualHeadS4D.

    Args:
        checkpoint_path (str):
            Path to the S4D pre-trained .pt checkpoint.

    Returns:
        DualHeadS4D:
            The wrapped model with fresh main and auxiliary heads.
    """
    moe_config = {
        'type': 'moe_adapters',
        'layers': list(range(6, 12)),
        'num_experts': 8,
        'top_k': 2,
        'capacity_factor': 1.0,
    }
    backbone = create_model(
        'vitmoe_base_patch16_160',
        pretrained=False,
        num_classes=NUM_CLASSES,  # placeholder, replaced by DualHeadS4D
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

        backbone.load_state_dict(new_sd, strict=False)

    return DualHeadS4D(backbone)


# =>> METRICS

def compute_metrics(preds, labels):
    """
    Compute UAR, WAR, and both F1 variants on the dominant label.

    Args:
        preds (list[int]): Predicted class indices (main head argmax).
        labels (list[int]): Ground-truth dominant-label indices.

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


def compute_flexible_accuracy(preds, ml_vectors):
    """
    Fraction of samples where the main head's prediction is present
    anywhere in the ground-truth multi-label vector, not just as the
    dominant label.

    Args:
        preds (list[int]):
            Main head predictions, in EMOTION_NAMES order.
        ml_vectors (list[list[float]]):
            Ground-truth multi-label vectors, in VECTOR_ORDER (alphabetical).

    Returns:
        float: Flexible accuracy as a percentage.
    """
    p = np.array(preds)
    ml = np.array(ml_vectors)
    if len(p) == 0:
        return 0.
    correct = 0
    for i in range(len(p)):
        pred_name = EMOTION_NAMES[p[i]]
        vec_idx   = VECTOR_ORDER.index(pred_name)
        if ml[i][vec_idx] > 0.5:
            correct += 1
    return correct / len(p) * 100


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
    Fetch the MoAE router's load-balancing loss.

    Not to be confused with the auxiliary classification head - this is
    an internal loss from the backbone's mixture-of-experts routers.
    """
    return (model.module.get_aux_loss() if hasattr(model, 'module')
            else model.get_aux_loss())


def set_backbone_trainable(model, trainable):
    """Freeze or unfreeze the backbone; both classification heads always stay trainable."""
    base = model.module if hasattr(model, 'module') else model
    for param in base.backbone.parameters():
        param.requires_grad = trainable
    for param in base.main_head.parameters():
        param.requires_grad = True
    for param in base.aux_head.parameters():
        param.requires_grad = True


# =>> TRAINING LOOP

def train_epoch(model, loader, optimizer, ce_crit, bce_crit, device,
                 aux_weight, use_moe_aux_loss=True):
    """Run one training epoch. use_moe_aux_loss is turned off while the backbone is frozen."""
    model.train()
    total_loss, all_preds, all_labels = 0, [], []

    for videos, dom_labels, ml_vectors in loader:
        videos     = videos.to(device, non_blocking=True)
        dom_labels = dom_labels.to(device, non_blocking=True)
        ml_vectors = ml_vectors.to(device, non_blocking=True)

        optimizer.zero_grad()
        main_logits, aux_logits = model(videos)

        loss = ce_crit(main_logits, dom_labels) + aux_weight * bce_crit(aux_logits, ml_vectors)
        if use_moe_aux_loss:
            loss = loss + 0.01 * get_aux_loss(model).to(device)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(main_logits.argmax(1).cpu().numpy())
        all_labels.extend(dom_labels.cpu().numpy())

    uar, war, _, _ = compute_metrics(all_preds, all_labels)
    return total_loss / len(loader), uar, war


@torch.no_grad()
def eval_epoch(model, loader, ce_crit, bce_crit, device, aux_weight):
    """Run one evaluation pass, also computing flexible accuracy against the multi-label vectors."""
    model.eval()
    total_loss, all_preds, all_labels, all_ml_true = 0, [], [], []

    for videos, dom_labels, ml_vectors in loader:
        videos     = videos.to(device, non_blocking=True)
        dom_labels = dom_labels.to(device, non_blocking=True)
        ml_vectors = ml_vectors.to(device, non_blocking=True)

        main_logits, aux_logits = model(videos)
        loss = ce_crit(main_logits, dom_labels) + aux_weight * bce_crit(aux_logits, ml_vectors)
        total_loss += loss.item()

        all_preds.extend(main_logits.argmax(1).cpu().numpy())
        all_labels.extend(dom_labels.cpu().numpy())
        all_ml_true.extend(ml_vectors.cpu().numpy())

    uar, war, f1w, f1m = compute_metrics(all_preds, all_labels)
    flex_acc = compute_flexible_accuracy(all_preds, all_ml_true)
    return (total_loss / max(len(loader), 1), uar, war, f1w, f1m, flex_acc,
            all_preds, all_labels, all_ml_true)


# =>> MAIN TRAINING FUNCTION

def run_random_split(df, args, device):
    """
    Split the dataset 80/20 (stratified on the dominant label), then run
    the two-stage fine-tuning schedule and track the best checkpoint by
    UAR (ties broken by F1-macro, then WAR).

    Args:
        df (pandas.DataFrame):
            Filtered dataframe with 'filename' and 'reported_emotion' columns.
        args (argparse.Namespace):
            Parsed command-line arguments.
        device (torch.device):
            cuda or cpu.
    """
    print(f'\nRandom 80/20 Split - {NUM_CLASSES} Classes (dual-head, multi-label aware)')
    print(f'Main head order:  {EMOTION_NAMES}')
    print(f'Aux head order:   {VECTOR_ORDER} (alphabetical)')
    print(f'Priority order:   {PRIORITY_ORDER}')
    print(f'Total samples: {len(df)}')
    print('=' * 60)

    samples = [
        (r['filename'].replace('.webm', ''),
         EMOTION_TO_IDX[get_dominant_label(r['reported_emotion'])],
         get_multilabel_vector(r['reported_emotion']))
        for _, r in df.iterrows()
    ]
    dom_labels_all = [s[1] for s in samples]

    train_samples, test_samples = train_test_split(
        samples, test_size=0.2, random_state=42, stratify=dom_labels_all
    )
    print(f'Train: {len(train_samples)} | Test: {len(test_samples)}')

    tr_ds = FrameDataset(train_samples, args.frames_dir, mode='train')
    te_ds = FrameDataset(test_samples,  args.frames_dir, mode='test')

    tr_labels    = tr_ds.get_labels()
    class_counts = np.bincount(tr_labels, minlength=NUM_CLASSES)
    print('\nTrain dominant-label distribution:')
    for name, count in zip(EMOTION_NAMES, class_counts):
        print(f'  {name:<12}: {count}')

    n_multilabel = sum(1 for s in samples if sum(s[2]) > 1)
    print(f'\nMulti-labelled samples: {n_multilabel} / {len(samples)} '
          f'({n_multilabel/len(samples)*100:.1f}%)')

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

    ce_crit  = nn.CrossEntropyLoss()
    bce_crit = nn.BCEWithLogitsLoss()

    best_uar, best_f1m, best_war, best_flex = -1., -1., -1., -1.
    best_p, best_l = [], []
    history = []
    os.makedirs(args.output_dir, exist_ok=True)

    def maybe_save_best(vu, vw, f1m, f1w, flex, p, l, ep, stage):
        """Update and checkpoint the best model seen so far, tie-broken by F1-macro then WAR."""
        nonlocal best_uar, best_f1m, best_war, best_flex, best_p, best_l
        is_better = (
            vu > best_uar + 1e-12 or
            (abs(vu - best_uar) <= 1e-12 and f1m > best_f1m + 1e-12) or
            (abs(vu - best_uar) <= 1e-12 and
             abs(f1m - best_f1m) <= 1e-12 and vw > best_war + 1e-12)
        )
        if is_better:
            best_uar, best_f1m, best_war, best_flex = vu, f1m, vw, flex
            best_p, best_l = list(p), list(l)
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save({
                'epoch': ep, 'stage': stage,
                'model_state_dict': state_dict,
                'uar': vu, 'war': vw, 'f1_macro': f1m, 'f1_weighted': f1w,
                'flexible_accuracy': flex,
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f'  New best model saved '
                  f'(UAR: {best_uar:.2f}%, F1-M: {best_f1m:.2f}%, WAR: {best_war:.2f}%, '
                  f'FlexAcc: {best_flex:.2f}%)')
            print_per_class(best_p, best_l)

    # ---- Stage 1: freeze backbone, train both heads ----
    print(f'\n{"=" * 60}')
    print(f'STAGE 1 - Heads-only warm-up ({args.warmup_epochs} epochs, lr={args.warmup_lr})')
    print('=' * 60)

    set_backbone_trainable(model, trainable=False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable params in Stage 1: {sum(p.numel() for p in head_params)/1e6:.2f}M')

    opt1 = torch.optim.AdamW(head_params, lr=args.warmup_lr, weight_decay=0.05)

    global_ep = 0
    for ep in range(1, args.warmup_epochs + 1):
        global_ep += 1
        t0 = time.time()
        tl, tu, tw = train_epoch(model, tr_loader, opt1, ce_crit, bce_crit, device,
                                  args.aux_weight, use_moe_aux_loss=False)
        vl, vu, vw, f1w, f1m, flex, p, l, ml = eval_epoch(
            model, te_loader, ce_crit, bce_crit, device, args.aux_weight)
        elapsed = time.time() - t0

        print(f'[S1] Epoch {ep:3d}/{args.warmup_epochs} ({elapsed:.0f}s) | '
              f'Train UAR: {tu:.2f}% | Test UAR: {vu:.2f}% WAR: {vw:.2f}% '
              f'F1-M: {f1m:.2f}% F1-W: {f1w:.2f}% FlexAcc: {flex:.2f}%')

        maybe_save_best(vu, vw, f1m, f1w, flex, p, l, global_ep, stage=1)

        history.append({
            'epoch': global_ep, 'stage': 1,
            'train_uar': tu, 'train_war': tw,
            'test_uar': vu, 'test_war': vw,
            'test_f1_macro': f1m, 'test_f1_weighted': f1w,
            'flexible_accuracy': flex,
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
        tl, tu, tw = train_epoch(model, tr_loader, opt2, ce_crit, bce_crit, device,
                                  args.aux_weight, use_moe_aux_loss=True)
        vl, vu, vw, f1w, f1m, flex, p, l, ml = eval_epoch(
            model, te_loader, ce_crit, bce_crit, device, args.aux_weight)
        sch.step()
        elapsed = time.time() - t0

        print(f'[S2] Epoch {ep:3d}/{args.epochs} ({elapsed:.0f}s) | '
              f'Train UAR: {tu:.2f}% | Test UAR: {vu:.2f}% WAR: {vw:.2f}% '
              f'F1-M: {f1m:.2f}% F1-W: {f1w:.2f}% FlexAcc: {flex:.2f}%')

        maybe_save_best(vu, vw, f1m, f1w, flex, p, l, global_ep, stage=2)

        history.append({
            'epoch': global_ep, 'stage': 2,
            'train_uar': tu, 'train_war': tw,
            'test_uar': vu, 'test_war': vw,
            'test_f1_macro': f1m, 'test_f1_weighted': f1w,
            'flexible_accuracy': flex,
        })
        with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    # ---- wrap-up ----
    _, bw, bf1w, bf1m = compute_metrics(best_p, best_l)
    print('\n' + '=' * 60)
    print('TRAINING COMPLETE')
    print('=' * 60)
    print(f'Best UAR:               {best_uar:.2f}%')
    print(f'Best WAR:               {bw:.2f}%')
    print(f'Best F1-Macro:          {bf1m:.2f}%')
    print(f'Best F1-Weighted:       {bf1w:.2f}%')
    print(f'Best Flexible Accuracy: {best_flex:.2f}%')
    print_per_class(best_p, best_l)

    with open(os.path.join(args.output_dir, 'final_results.json'), 'w') as f:
        json.dump({
            'experiment': 'Random 80/20 - 7 Classes (dual-head, multi-label aware)',
            'n_train': len(train_samples),
            'n_test':  len(test_samples),
            'n_multilabel_total': n_multilabel,
            'warmup_epochs': args.warmup_epochs,
            'finetune_epochs': args.epochs,
            'aux_weight': args.aux_weight,
            'best_uar': float(best_uar),
            'best_war': float(bw),
            'best_f1_macro':    float(bf1m),
            'best_f1_weighted': float(bf1w),
            'best_flexible_accuracy': float(best_flex),
        }, f, indent=2)
    print(f'\nResults saved to {args.output_dir}/')


# =>> ENTRY POINT

def parse_args():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(description='S4D dual-head fine-tuning - Random 80/20 split, 7 classes, multi-label aware')
    parser.add_argument('--videos_dir',  required=True)
    parser.add_argument('--frames_dir',  default='/path/to/data/frames')
    parser.add_argument('--csvs_dir',    required=True)
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--output_dir',  default='/path/to/experiments/results/random_7class_multilabel')
    parser.add_argument('--epochs',        type=int,   default=50)
    parser.add_argument('--warmup_epochs', type=int,   default=8)
    parser.add_argument('--warmup_lr',     type=float, default=1e-3)
    parser.add_argument('--batch_size',  type=int,   default=16)
    parser.add_argument('--lr',          type=float, default=5e-5)
    parser.add_argument('--aux_weight',  type=float, default=0.3,
                        help='Weight of the multi-label auxiliary BCE loss relative to the main CE loss')
    parser.add_argument('--num_workers', type=int,   default=4)
    return parser.parse_args()


def main():
    """Load and filter the dataset, extract frames if needed, then run the dual-head training."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)

    if 'CUDA_VISIBLE_DEVICES' not in os.environ or os.environ['CUDA_VISIBLE_DEVICES'] == '-1':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'GPUs available: {torch.cuda.device_count()}')
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')

    csv_files = glob.glob(os.path.join(args.csvs_dir, '**', '*.csv'), recursive=True)
    print(f'\nCSVs found: {len(csv_files)}')
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    # Multi-label entries are kept as-is here (not reduced to the first
    # emotion listed) - the dominant label and multi-label vector are
    # both derived downstream from the full tag string.
    df['filename'] = df['local_path'].apply(
        lambda x: os.path.basename(str(x)) if pd.notna(x) else None)

    files_on_disk = set(os.listdir(args.videos_dir))
    df = df.drop_duplicates(subset='filename')
    df = df.dropna(subset=['filename', 'reported_emotion', 'user_id'])
    df = df[df['filename'].apply(lambda x: x in files_on_disk)].copy()

    def all_labels_valid(s):
        return all(e.strip() in EMOTION_TO_IDX for e in str(s).split(','))
    df = df[df['reported_emotion'].apply(all_labels_valid)].copy()

    print(f'Valid samples: {len(df)} | Users: {df["user_id"].nunique()}')

    df['dominant'] = df['reported_emotion'].apply(get_dominant_label)
    print('\nDominant-label distribution (7 classes):')
    print(df['dominant'].value_counts().to_string())

    n_ml = df['reported_emotion'].apply(lambda s: ',' in str(s)).sum()
    print(f'\nMulti-labelled samples: {n_ml} / {len(df)} ({n_ml/len(df)*100:.1f}%)')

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
