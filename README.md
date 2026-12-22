# ECHO — Aligning Audio Emotion Models to the Brain

> An audio emotion classifier whose internal representation is trained to match how the human brain (EEG) encodes emotion.

## Overview
Standard audio emotion classifiers assume that acoustically similar clips share an emotion, an assumption that often fails. ECHO instead uses **EEG brain responses as alignment targets**, so the audio embedding space is reorganised to match neural representations of emotion.

## Context & attribution
- Completed as a task for the Brain & Cognitive Society (BCS), IIT Kanpur, 2026. The audio clips and EEG embeddings were provided with the task and are not redistributed here.
- Audio features come from VGGish (via `torchvggish`).
- Implementation, experiments and report are my own.
- **Companion repository:** this task and [eeg-workload-decoder](https://github.com/ishitarane767/eeg-workload-decoder) were originally submitted together in one repository (`Ishita_Rane_BCS_secytasks2026`, this repo's earlier name). They were split because they share no code, data or method.

## Data
500 audio clips across 7 emotion classes. Each clip is paired with a 200-dimensional EEG embedding derived from 11 subjects. The data is split into train, validation and test sets (70 test clips).

## Method
- VGGish audio embeddings → residual projection blocks → an emotion classification head.
- An additional loss aligns the audio projections with the corresponding EEG embeddings.
- Training: 300 epochs, batch size 64, cosine-annealing learning rate, selection by validation Macro-F1.
- Compared against an audio-only baseline.

## Results
From the notebook output, on the test set (70 clips):

| Metric | Audio-only | Brain-aligned | Δ |
|---|---|---|---|
| Accuracy | 0.1857 | **0.2286** | +0.043 |
| Macro-F1 | 0.1868 | **0.1933** | +0.006 |
| Weighted-F1 | 0.1872 | **0.2092** | +0.022 |

Brain alignment gives a consistent but small improvement. Absolute performance is modest, as expected with 500 clips across 7 classes; chance is about 0.14. The analysis is in [`reports/echo_report.pdf`](reports/echo_report.pdf).

## Repository structure
```
notebooks/
  echo_brain_aligned_audio_emotion.ipynb
reports/
  echo_report.pdf
README.md
```

## Getting started
Open the notebook in Google Colab and point the data paths (`/content/drive/MyDrive/...`) to your copy of the task data.
```bash
pip install torch torchvggish scikit-learn pandas matplotlib
```

## Limitations & next steps
- A small dataset with a 70-clip test set gives high variance, so cross-validation would give more reliable estimates.
- Next: alternative audio encoders (e.g. wav2vec 2.0), representational similarity analysis between audio and EEG spaces.

## Tech stack
PyTorch · torchvggish · scikit-learn · NumPy/pandas · Matplotlib
