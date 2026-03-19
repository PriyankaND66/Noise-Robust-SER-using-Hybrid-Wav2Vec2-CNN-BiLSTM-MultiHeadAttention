# Hybrid Wav2Vec2–CNN–BiLSTM with Multi-Head Self-Attention for Noise-Robust Speech Emotion Recognition

> **IEEE Conference Paper** — KLE Technological University, Hubballi, India

## 📌 Overview

This project presents a **hybrid deep learning architecture** for **Speech Emotion Recognition (SER)** that is designed to work robustly under real-world noisy conditions. The model combines:

- **Wav2Vec2-XLSR** (self-supervised speech backbone)
- **1D CNN** (local spectral feature extraction)
- **Bidirectional LSTM** (temporal context modeling)
- **Multi-Head Self-Attention** (emotionally salient frame selection)

The system classifies speech into **8 emotion categories** — *Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised* — and achieves a best test accuracy of **77.50%** on a noise-augmented dataset with strict speaker-independent evaluation.

---

## 👥 Authors

| Name | Email |
|---|---|
| Priyanka N D | priyanka.niranjan66@gmail.com |
| Divya Patil | dgpatil2005@gmail.com |
| Swateja Patil | swatejapatil3@gmail.com |
| Harshavardhana Undodi | harshavardhanabundodi@gmail.com |
| **Guruprasad Konnurmath** *(Guide)* | guruprasad.konnurmath@kletech.ac.in |

---

## 📂 Repository Structure

```
ML and DL/
├── ser.tex                    # LaTeX source of the IEEE conference paper
├── MLDL_Final (1).ipynb       # Jupyter Notebook with model training & evaluation code
├── IEEEtran.cls               # IEEE LaTeX class file
├── 77.5/                      # Result figures and visualizations
│   ├── AccuracyOverEpochs--LossOverEpoch.jpeg
│   ├── ConfusionMatrix-Wav2Vec2 Hybrid.jpeg
│   ├── Per-Class Precision,Recall,F1-Score.jpeg
│   ├── Per-Class Recall Accuracy.jpeg
│   ├── MelSpectrogram+Gradcam.jpeg
│   ├── Grad-CAM_Impo Time Regions.jpeg
│   └── MelSpectrogram(True Label_Neutral).jpeg
└── README.md                  # This file
```

---

## 🗂️ Datasets

### RAVDESS (Speech)
- **1,440** audio-only utterances (16-bit, 48 kHz)
- 24 professional actors (12 male, 12 female)
- 8 emotion classes

### UrbanSound8K (Noise)
- **8,732** labeled urban sound clips (< 4 s each)
- 10 noise categories (e.g., street music, drilling, siren)
- Used to inject realistic background noise

### Noise-Augmented Dataset Construction

| Parameter | Training Set | Test Set |
|---|---|---|
| Speech Source | RAVDESS Actors 1–20 | RAVDESS Actors 21–24 |
| Noise Source | UrbanSound8K Folds 1–8 | UrbanSound8K Folds 9–10 |
| SNR Levels | 5, 10, 15 dB | 5, 10, 15 dB |
| **Total Files** | **3,600** | **720** |

> ⚠️ **Strict Split Strategy**: Neither the speakers nor the noise samples in the test set were ever seen during training — preventing data leakage.

---

## 🏗️ Model Architecture

```
Raw Audio
  │
  ▼
┌──────────────────────────────┐
│  Dynamic Online Augmentation │  (Noise injection, Time stretching, Pitch shifting)
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Wav2Vec2-XLSR-300M Backbone │  → Contextual embeddings (B, T, 1024)
│  (Frozen / Low LR fine-tune) │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Dual 1D-CNN Layers          │  → Local feature extraction (dim: 1024 → 256)
│  (BatchNorm + ReLU + MaxPool)│
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Bidirectional LSTM          │  → Temporal context (hidden=128, output=256)
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Multi-Head Self-Attention   │  → Salient frame selection
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Global Avg + Max Pooling    │  → Fixed-size utterance embedding
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Classifier (Linear + Softmax)│ → 8-class emotion prediction
└──────────────────────────────┘
```

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW (weight decay = 0.01) |
| Batch Size | 8 (× 2 gradient accumulation = effective 16) |
| Epochs | 25 (early stopping applied) |
| Backbone LR | 1 × 10⁻⁶ |
| Head LR | 5 × 10⁻⁴ |
| LR Scheduler | Cosine Annealing with Warm Restarts (T₀=5, T_mult=2) |
| Label Smoothing | ε = 0.1 |
| Dropout | 0.2 – 0.4 |
| Audio Length | 4.0 s (zero-padded / center-cropped) |
| Sample Rate | 16 kHz |

---

## 📊 Results

### Overall Performance

| Metric | Value |
|---|---|
| **Best Validation Accuracy** | **77.50%** |
| Macro Average F1 | 0.766 |
| Weighted Average F1 | 0.770 |
| Improvement over HuBERT Baseline | +4.86% |

### Per-Class Performance

| Emotion | Precision | Recall | F1-Score |
|---|---|---|---|
| Neutral | 0.694 | 0.708 | 0.701 |
| Calm | 0.667 | 0.979 | 0.793 |
| Happy | 0.860 | 0.510 | 0.641 |
| Sad | 0.690 | 0.625 | 0.656 |
| **Angry** | **0.965** | **0.854** | **0.906** |
| Fearful | 0.880 | 0.688 | 0.772 |
| Disgust | 0.856 | 0.865 | 0.860 |
| Surprised | 0.698 | 0.938 | 0.800 |

### Key Observations
- **High-arousal emotions** (Angry, Disgust, Surprised) are recognized with high accuracy due to distinct prosodic signatures.
- **Happy** has the lowest recall (~51%) because it acoustically overlaps with Neutral tones.
- **Grad-CAM visualizations** confirm the model focuses on emotionally meaningful acoustic regions rather than noise artifacts.

---

## 🔍 Explainability

The project includes **Grad-CAM** (Gradient-weighted Class Activation Mapping) analysis to interpret model decisions:

- **Mel-spectrogram overlays** show which time-frequency regions the model attends to.
- **Temporal importance plots** reveal that the model focuses on spectral energy shifts where emotional cues are strongest.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- PyTorch
- Hugging Face Transformers (`transformers`)
- `librosa`, `torchaudio`
- `scikit-learn`, `matplotlib`, `seaborn`

### Usage
1. **Download Datasets**:
   - [RAVDESS](https://zenodo.org/record/1188976)
   - [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html)

2. **Prepare the Noise-Augmented Dataset**: Mix RAVDESS and UrbanSound8K audio at SNR levels of 5, 10, and 15 dB following the strict split strategy described above.

3. **Run the Notebook**: Open `MLDL_Final (1).ipynb` in Jupyter and execute cells sequentially to train and evaluate the model.

4. **Compile the Paper** *(optional)*: Use a LaTeX editor (e.g., Overleaf, TeXstudio) to compile `ser.tex` into a PDF.

---

## 📝 Citation

If you use this work, please cite:

```bibtex
@inproceedings{priyanka2026hybrid,
  title     = {Hybrid Wav2Vec2--CNN--BiLSTM with Multi-Head Self-Attention for Noise Robust Speech Emotion Recognition},
  author    = {Priyanka, N D and Patil, Divya and Patil, Swateja and Undodi, Harshavardhana and Konnurmath, Guruprasad},
  booktitle = {IEEE Conference},
  year      = {2026}
}
```

---

## 🔮 Future Work

- Fine-tuning deeper layers of Wav2Vec2 or replacing BiLSTM with Transformer encoders
- Evaluation on larger, multilingual datasets and real-world noisy environments
- Lightweight model compression for on-device SER deployment
- Cross-corpus adaptation and domain generalization techniques

---

## 📄 License

This project is for academic and research purposes. Please contact the authors for any commercial use inquiries.
