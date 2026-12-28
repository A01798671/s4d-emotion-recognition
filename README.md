# Dynamic Facial Expression Recognition with S4D

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-0891B2)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-7C3AED)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![HPC](https://img.shields.io/badge/High_Performance_Computing-2563EB)

## Overview

This research project investigates Dynamic Facial Expression
Recognition (DFER) using Static-for-Dynamic (S4D), a
Vision Transformer-based architecture incorporating
Mixture-of-Adapter-Experts (MoAE).

The research explores the effectiveness of video-based deep
learning models for facial expression classification across
different dataset sizes, classification schemes, and
experimental evaluation protocols.

Experiments were conducted using the Ceres High-Performance
Computing (HPC) infrastructure at the University of Essex,
United Kingdom.

## Problem Statement

Dynamic Facial Expression Recognition presents several
challenges, including temporal variability, individual
differences in facial expressions, class imbalance, and
limited labelled training data.

Unlike static image classification, video-based emotion
recognition requires models to capture facial information
across multiple frames and temporal changes.

Furthermore, models evaluated using random data partitions
may perform significantly worse when evaluated on previously
unseen individuals.

This project investigates these challenges through systematic
experimentation with different model configurations,
dataset sizes, and evaluation protocols.

## Research Objectives

- Investigate S4D for video-based facial expression recognition.
- Fine-tune pretrained Vision Transformer architectures.
- Evaluate seven-class emotion classification.
- Explore three-class emotional valence classification.
- Compare single-head and dual-head classification architectures.
- Investigate generalisation across unseen participants.
- Evaluate the model using the DFEW benchmark.
- Analyse the impact of different experimental protocols.

## Model Architecture

The project uses the S4D architecture with a pretrained
Vision Transformer backbone and Mixture-of-Adapter-Experts.

The upstream model leverages pretraining on VoxCeleb2
and AffectNet.

### Architecture Components

- Vision Transformer (ViT-B/16) with 160×160 model inputs.
- Mixture-of-Adapter-Experts in the last six transformer layers.
- Eight experts with top-2 routing.
- Video-based temporal representation learning.
- Standard S4D image/video modality heads for the main experiments.
- An additional multi-label classification head in the dual-head experiment.
- Transfer learning and end-to-end fine-tuning.

```mermaid
flowchart TD
    A[Input Video] --> B[Frame Extraction]
    B --> C[Uniform Sampling - 16 Frames]
    C --> D[Resizing and Normalisation]
    D --> E[S4D Vision Transformer Backbone]
    E --> F[Mixture-of-Adapter-Experts]
    F --> G[Classification Head]
    G --> H[Emotion Predictions]
    H --> I[Performance Evaluation]
```

The diagram represents the conceptual processing pipeline.
The adapter experts are integrated within the transformer
architecture.

The standard training scripts keep the original S4D
image and video modality heads and use the video-side
outputs for emotion classification. The multi-label
experiment wraps the same backbone with two additional
task heads: a seven-way dominant-emotion head and an
auxiliary multi-label head. Those task heads are distinct
from the original S4D modality heads.

## Emotion Classes

The seven-class classification scheme includes:

- Happiness
- Sadness
- Anger
- Fear
- Surprise
- Disgust
- Neutral

A three-class emotional valence configuration was also
investigated to explore a simplified classification task.

| Valence class | Source emotions |
|---------------|-----------------|
| Positive | Happiness |
| Neutral | Neutral, Surprise |
| Negative | Sadness, Fear, Anger, Disgust |

For samples with more than one annotated emotion, the
standard seven-class and three-class scripts keep only the
first listed emotion. The multi-label script instead
derives a dominant label using this priority order:

`Anger > Disgust > Fear > Sadness > Surprise > Happiness > Neutral`

and also builds a seven-dimensional multi-label vector
from every annotated emotion.

## Dataset and Preprocessing

The experimental research involved three dataset sizes:

| Dataset | Number of Videos |
|---------|-----------------:|
| Initial Dataset | 360 |
| Extended Dataset | 643 |
| Final Dataset | 754 |

An additional evaluation was conducted using the Dynamic
Facial Expression in the Wild (DFEW) dataset.

The project-specific dataset is not distributed with this
repository. The training scripts expect annotation CSV
files with at least the following columns:

| Column | Description |
|--------|-------------|
| `reported_emotion` | One emotion label, or a comma-separated list of labels. |
| `local_path` | Path or filename of the corresponding `.webm` video. |
| `user_id` | Participant identifier used for subject-level grouping. |

The scripts derive the video filename from `local_path`
and do not require any other participant records. DFEW
experiments expect the official fold CSV files and
pre-extracted frame folders.

### Video Preprocessing

The preprocessing pipeline includes:

1. Video frame extraction using FFmpeg at 25 fps, with
   frames resized to 256×256 JPEG images.
2. Uniform sampling of 16 frames per video.
3. Resizing of sampled frames to the 160×160 model input.
4. Pixel normalisation with mean and standard deviation
   of 0.5.
5. Training-time augmentation with horizontal flipping
   and colour jitter.
6. Conversion into PyTorch tensors.

## Training Methodology

The training pipeline uses a two-stage fine-tuning strategy.

### Stage 1 — Classification Head Warm-up

The pretrained backbone is frozen while the classification
head is trained to adapt to the target emotion classes.

### Stage 2 — Full Fine-tuning

The backbone is unfrozen, allowing end-to-end optimisation
of the model.

The training configuration incorporates AdamW optimisation
and cosine annealing learning rate scheduling.

## High-Performance Computing

The experiments were conducted on the Ceres HPC infrastructure
at the University of Essex.

The computational workflow involved:

- GPU-accelerated deep learning.
- CUDA-based computation.
- Conda environment management.
- Grid Engine job scheduling.
- Batch execution of training experiments.
- Model checkpoint management.
- Automated evaluation and result logging.

The repository includes the original HPC job scripts to
document the experimental execution environment.

Environment-specific paths and resource configurations
must be adapted when running the experiments elsewhere.

## Evaluation Protocols

The research explored multiple experimental evaluation
strategies.

| Protocol | Description |
|----------|-------------|
| Random 80/20 | Random video-level training and evaluation split. |
| LOSO | Leave-One-Subject-Out evaluation. |
| Group K-Fold | Historical group-based cross-validation with three folds. Source code is not included in this repository. |
| DFEW 5-Fold | Evaluation using the five official DFEW partitions. |

The Random 80/20, LOSO, and DFEW implementations select
checkpoints using evaluation-set UAR.

### Evaluation Metrics

- **UAR:** Unweighted Average Recall.
- **WAR:** Weighted Average Recall.
- **F1-M:** Macro F1-Score.
- **F1-W:** Weighted F1-Score.
- **Flexible Accuracy:** Evaluates whether a predicted emotion
  belongs to the set of annotated emotions.

## Experimental Results

The tables below report historical experimental results.
These figures have not been independently reproduced from
the current repository contents.

Group K-Fold and Video Swin results come from historical
experiments whose source code is not included here.

### Phase I — Initial Exploration

Dataset containing 360 videos.

| Experiment | Classes | UAR | WAR | F1-M | F1-W |
|------------|--------:|----:|----:|-----:|-----:|
| Random 80/20 | 7 | 61.39% | 20.83% | 58.13% | 23.23% |
| Random 80/20 | 3 | 38.37% | 16.36% | 16.11% | 11.66% |
| LOSO | 7 | 33.33% | 5.91% | 5.74% | 1.21% |
| LOSO | 3 | 43.58% | 27.69% | 24.82% | 22.14% |
| Group K-Fold (K=3) | 3 | 42.63% | 19.39% | 20.02% | 17.14% |
| Group K-Fold (K=3) | 7 | 25.60% | 5.83% | 5.73% | 1.65% |
| Video Swin — Random 80/20 | 7 | 51.43% | 11.11% | 19.61% | 3.84% |

### Phase II — Dataset Expansion

Dataset containing 643 videos, using a single-head architecture
and the first annotated emotion.

| Experiment | Classes | UAR | WAR | F1-M | F1-W |
|------------|--------:|----:|----:|-----:|-----:|
| Random 80/20 | 7 | 63.77% | 65.12% | 61.29% | 65.34% |
| Random 80/20 | 3 | 62.12% | 68.99% | 63.02% | 67.86% |
| LOSO | 7 | 15.02% | 32.35% | 13.73% | 31.10% |
| LOSO | 3 | 38.27% | 38.41% | 37.13% | 39.27% |

### Phase III — Multi-label Learning

Dataset containing 754 videos.

| Architecture | Classes | UAR | WAR | F1-M | F1-W | Flexible Acc. |
|--------------|--------:|----:|----:|-----:|-----:|--------------:|
| Dual-head, multi-label | 7 | 46.81% | 52.98% | 45.28% | 53.12% | 57.62% |
| Single-head | 7 | 62.03% | 56.29% | 54.54% | 57.59% | — |
| Single-head | 3 | 62.97% | 64.90% | 63.12% | 64.68% | — |

All experiments in this phase used random 80/20 partitions.

Additional LOSO experiments were not conducted on the
754-video dataset. Generalisation to unseen participants
therefore remains unevaluated for this dataset.

### Phase IV — DFEW Benchmark

The S4D model was evaluated using the five official DFEW
data partitions.

| Metric | Reported Result |
|--------|----------------:|
| UAR | 59.90% |
| WAR | 69.77% |
| F1-Macro | 60.31% |
| F1-Weighted | 69.61% |

These are historical experimental results that have not
been independently reproduced. The aggregation method
should be verified against the original experiment logs
before making direct comparisons with published benchmarks.

## Discussion

The experiments highlight several important observations.

### Dataset Expansion

The results improved across several metrics between the
initial 360-video experiments and subsequent experiments
using 643 videos.

However, differences in experimental conditions prevent these
improvements from being attributed exclusively to dataset size.

### Subject-Independent Generalisation

The LOSO experiments demonstrated substantial performance
degradation compared with random video-level partitions.

These findings highlight the difficulty of learning facial
expression representations that generalise across individuals.

### Classification Granularity

Three-class classification achieved higher scores in several
experiments than seven-class classification.

However, these configurations represent different prediction
tasks and should not be directly interpreted as equivalent
performance comparisons.

### Multi-label Classification

The dual-head architecture explored the use of multiple
emotion annotations to represent cases in which facial
expressions may not correspond to a single emotion category.

Its flexible accuracy reached 57.62% in the 754-video
random-split experiment.

### External Benchmark Evaluation

The DFEW experiments extended the evaluation beyond the
project-specific dataset, providing an additional perspective
on the model's performance using established benchmark
partitions.

## Limitations

Several methodological limitations were identified
during the research.

- Random video-level splits may contain related recordings
  from the same session or participant in both training
  and evaluation sets.
- Subject-independent experiments demonstrated limited
  generalisation to unseen individuals.
- The original Random 80/20, LOSO, and DFEW implementations
  selected checkpoints based on evaluation-set UAR,
  introducing potential optimistic selection bias.
- No additional LOSO evaluation was performed on the
  754-video dataset.
- The reported historical metrics have not been
  independently reproduced and should be verified against
  the original experiment logs.
- Training requires substantial computational resources.
- Facial expression classifications should not be
  interpreted as definitive measurements of an individual's
  internal emotional or psychological state.

The reported results should therefore be interpreted as
exploratory research findings rather than independently
validated production performance.

Future experiments should incorporate participant-aware
splitting, independent validation sets for checkpoint
selection, and strictly held-out test evaluation.

## Repository Structure

```text
s4d-emotion-recognition/
├── emotion_recognition/
│   ├── job_scripts/
│   ├── train_dfew_5fold.py
│   ├── train_loso_3class.py
│   ├── train_loso_7class.py
│   ├── train_random_3class.py
│   ├── train_random_7class.py
│   ├── train_random_7class_multilabel.py
│   ├── export_predictions_random_3class.py
│   └── export_predictions_random_7class.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Deep Learning | PyTorch, Torchvision, timm |
| Architecture | S4D, Vision Transformers, MoAE |
| Video Processing | FFmpeg, Pillow |
| Data Processing | NumPy, Pandas |
| Evaluation | Scikit-learn |
| GPU Computing | CUDA |
| Infrastructure | Ceres HPC |
| Environment Management | Conda |
| Job Scheduling | Grid Engine |

## Reproducibility

The repository provides the training and evaluation
scripts for the Random 80/20, LOSO, multi-label, and DFEW
experiments. Group K-Fold and Video Swin source code is
not included.

The original experiments were run in a Python 3.9
environment. `requirements.txt` lists the packages used by
the training scripts, but current dependency versions have
not been validated against that original environment.

To reproduce the experiments, users require:

- A Python 3.9 environment compatible with the original setup.
- Access to the upstream S4D implementation.
- Compatible pretrained model checkpoints loaded only
  from trusted sources.
- Access to the corresponding datasets.
- FFmpeg for video preprocessing.
- Adequate GPU computing resources.

The original HPC job scripts document the experimental
configuration and can be adapted to compatible computing
environments. Personal filesystem paths and internal
cluster hostnames have been replaced with generic
placeholders.

The repository does not distribute participant videos,
private research datasets, participant-level predictions,
or pretrained checkpoints.

## Security

Pretrained checkpoints should only be loaded from trusted
sources. The training scripts deserialise checkpoint files
and must not be pointed at untrusted or unverified model
weights.

## Future Research

- Independent validation-based checkpoint selection.
- Participant-independent evaluation protocols.
- Improved class imbalance handling.
- Extended multi-label learning experiments.
- Cross-dataset generalisation.
- Comparison against additional video-based architectures.
- Improved experimental reproducibility.
- Computational efficiency analysis.

## Conclusion

This research investigated the application of Static-for-Dynamic
Vision Transformer architectures to facial expression
recognition using video data.

Through multiple experimental phases, the project explored
different dataset sizes, classification approaches,
fine-tuning strategies, and evaluation protocols.

The findings highlight both the potential and the limitations
of deep learning-based facial expression recognition,
particularly when generalising to previously unseen individuals.

The project demonstrates practical experience in computer
vision research, transfer learning, GPU-accelerated model
training, high-performance computing, and critical
experimental evaluation.

## References and Acknowledgements

- S4D upstream implementation:
  https://github.com/MSA-LMC/S4D
- Dynamic Facial Expression in the Wild (DFEW).
- University of Essex — Ceres HPC infrastructure.

This project builds upon the original S4D architecture.
The experimental pipelines, fine-tuning configurations,
and evaluations form the focus of this repository.

---

**Alberto Cebreros**

AI/ML Engineer | MSc in Artificial Intelligence