# BioSynergy

BioSynergy learns representations of synchronized ECG, EEG, and EMG signals through self-supervised learning.

## Motivation

During sleep, a brief change in brain activity can coincide with a cardiac response. The timing of these events can reveal physiological coordination that is difficult to observe in either signal alone.

BioSynergy models three kinds of information together: patterns shared across signals, patterns specific to one signal, and relationships between signals as they change over time.

## Model

![BioSynergy architecture showing the state and change pathways and the three representation components](figures/architecture.png)

Each signal is divided into one-second patches. The model summarizes the surrounding physiological context with **state tokens** and tracks local dynamics at multiple timescales with **change tokens**.

| Component | How it is learned |
| --- | --- |
| Shared state (R) | Fuses state tokens across modalities. |
| Modality-specific information (U) | Extracts what remains in each modality after accounting for the shared state. |
| Cross-modal coordination (S) | Uses pairwise products and differences of change tokens to guide attention over the fused state. |

## Model specifications

| Setting | Value |
| --- | --- |
| Input modalities | ECG, EEG, EMG |
| Sampling rate | 256 Hz per modality |
| Patch length | 1 second (256 samples) |
| Maximum sequence length | 64 patches |
| Temporal transformer layers | 3 |
| Attention heads per layer | 8 |
| Hidden dimension | 256 |
| Dropout | 0.1 |

## Pretraining

A student model learns from masked patches and randomly withheld modalities using targets from a teacher model. The contrastive objective uses swapped coordination representations as hard negatives to encourage sensitivity to how signals interact.

## Downstream tasks

| Dataset | Tasks |
| --- | --- |
| PhysioNet 2018 | Sleep staging, arousal detection |
| DREAMT | Sleep staging, hypopnea detection |
| MultiPhysio-HRC | Anxiety and workload classification |
