# 🧬 RNA Secondary Structure Prediction Pipeline

> Deep Learning-Based Prediction of RNA Three-Dimensional Structure from Primary Sequences  
> **Shaik Suhana** · 23STUCHH010560 · BTECH CSE (2023–2027) · SP301 · IFHE University

---

## 📌 Overview

This project implements a complete end-to-end computational pipeline for RNA secondary structure prediction using three progressive approaches:

| Component | Method | Output |
|---|---|---|
| **ML Model** | Random Forest (scikit-learn) | Per-position structural label (0/1/2) |
| **DL Transformer** | Transformer + PairwiseLayer (TensorFlow) | N×N contact probability matrix → PDB |
| **Web App** | Nussinov DP + FastAPI + NGL Viewer | Dot-bracket + family + 3D visualization |

All three components share RNA data sourced from the [RCSB Protein Data Bank](https://www.rcsb.org), preprocessed using BioPython, and stored in HDF5 format.

---

## 📁 Project Structure

```
rna_pipeline_improved/
│
├── pipeline.py               # Master pipeline orchestrator
├── run_pipeline.py           # Entry point — run this to build the dataset
├── rcsb_downloader.py        # Downloads PDB files from RCSB
├── pdb_processor.py          # Extracts RNA sequences + P-atom coords via BioPython
├── sliding_window.py         # Fragments sequences into 50-nt windows (step=10)
├── hdf5_store.py             # Stores processed samples in HDF5 format
├── check_data.py             # Utility to inspect rna_dataset.h5 contents
├── checkpoint.json           # Tracks pipeline progress for resumable runs
├── requirements.txt          # Python dependencies
│
├── data/                     # Downloaded PDB files (auto-created)
│   └── *.pdb
│
├── rna_dataset.h5            # Processed dataset (auto-generated)
│
└── ml-dl_models/
    ├── data_loader.py        # Loads sequences from HDF5 + calls RNAfold for labels
    ├── utils.py              # Sequence & structure encoding utilities
    ├── rna_structure.py      # RNAfold wrapper — returns dot-bracket for a sequence
    │
    ├── ml-model.py           # Random Forest classifier (scikit-learn)
    ├── dl-model.py           # LSTM-based sequence model (TensorFlow/Keras)
    ├── dl-transformer-model.py  # Transformer + PairwiseLayer contact map predictor
    ├── rna_composer_export.py   # Export valid dot-bracket to RNAComposer FASTA
    │
    ├── rna_best.keras        # Best saved Transformer model (val_loss checkpoint)
    ├── rna_transformer_final_working.keras   # Final trained model
    ├── rna_composer_input.fasta              # RNAComposer-ready FASTA output
    └── rna_results.png       # Training + evaluation visualization (11 panels)
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.8 or higher
- [ViennaRNA](https://www.tbi.univie.ac.at/RNA/) installed and `RNAfold` available in PATH
- ~2 GB disk space for PDB files and dataset

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt** includes:
```
biopython
h5py
tqdm
requests
tensorflow>=2.10
scikit-learn
numpy
matplotlib
scipy
```

---

## 🚀 Quick Start

### Step 1 — Build the Dataset

Downloads PDB files from RCSB, extracts RNA sequences and coordinates, and stores 5,000 windowed samples in `rna_dataset.h5`:

```bash
cd rna_pipeline_improved/
python run_pipeline.py
```

> ⏱ Takes 5–15 minutes depending on internet speed. Progress is checkpointed — safe to interrupt and resume.

### Step 2 — Train the ML Baseline

```bash
cd ml-dl_models/
python ml-model.py
```

Trains a Random Forest classifier. Prints accuracy (~76%) to console.

### Step 3 — Train the Transformer DL Model

```bash
cd ml-dl_models/
python dl-transformer-model.py
```

Trains the Transformer + PairwiseLayer model for 30 epochs (with early stopping).  
Saves `rna_best.keras` and `rna_results.png` (11-panel evaluation dashboard).

### Step 4 — Export to RNAComposer

```bash
cd ml-dl_models/
python rna_composer_export.py
```

Generates `rna_composer_input.fasta` — paste into [RNAComposer](https://rnacomposer.cs.put.poznan.pl) to get a 3D PDB file.

---

## 🏗️ Architecture

### Data Pipeline

```
RCSB PDB  →  rcsb_downloader.py  →  *.pdb files
         →  pdb_processor.py    →  (sequence, P-coords)
         →  sliding_window.py   →  50-nt windows
         →  hdf5_store.py       →  rna_dataset.h5
```

### Encoding

| Symbol | Integer |
|--------|---------|
| A      | 0       |
| U      | 1       |
| G      | 2       |
| C      | 3       |
| Pad    | 4       |

| Structure | Label |
|-----------|-------|
| `(`       | 0     |
| `)`       | 1     |
| `.`       | 2     |

### Transformer Model Architecture

```
Input (B, 50)
  └─ Embedding(vocab=5, dim=64)          →  (B, 50, 64)
       └─ TransformerBlock × 3            →  (B, 50, 64)
            [MultiHeadAttention(heads=4)]
            [FFN(256) + Dropout(0.1)]
            [LayerNorm + Residual]
       └─ PairwiseInteractionLayer         →  (B, 50, 50)
            [concat(xi, xj, |xi-xj|)]
            [Dense(128) → Dense(64) → Dense(1)]
            [squeeze + symmetry + sigmoid]

Total parameters: 183,297
```

### Loss Function

Dynamic weighted binary cross-entropy addressing 1% contact density:

```python
pos_weight = neg_count / pos_count   # ~96× dynamic per batch, capped at 150×
loss = -(y * log(p) * pos_weight + (1-y) * log(1-p)) * diagonal_mask
```

---

## 📊 Results

### ML Model (Random Forest)

| Metric   | Value |
|----------|-------|
| Accuracy | ~76%  |

### DL Transformer Model

| Metric         | Value  |
|----------------|--------|
| Accuracy       | 0.7168 |
| F1 Score       | 0.0744 |
| Precision      | 0.1904 |
| Recall         | 0.9347 |
| Pair F1        | 0.2106 |
| Pair Recall    | 0.2357 |
| Best Threshold | 0.75   |
| Mean Char Acc  | ~45%   |

> High Recall (0.93) means the model detects the majority of true base pairs.  
> Improving Precision is the primary direction for future training iterations.

---

## 🌐 Web Application (RNAfold)

A standalone FastAPI + JavaScript web app for in-browser RNA structure prediction.

```bash
pip install fastapi uvicorn requests
uvicorn main:app --reload          # backend on :8000
python -m http.server 5500         # frontend on :5500
```

Open `http://localhost:5500` in your browser.

**Features:**
- Nussinov dynamic programming secondary structure prediction
- Rule-based RNA family classification (tRNA, rRNA, miRNA, mRNA, snRNA, ncRNA)
- Interactive 3D molecular visualization via NGL Viewer (WebGL)
- Real PDB structures fetched live from RCSB
- Dark biotech UI — no framework dependencies

---

## 🔧 Key Technical Notes

| Issue | Cause | Fix |
|---|---|---|
| `ValueError: Can not squeeze dim` | `tf.squeeze` in loss crashes when Keras strips trailing dim | Use `tf.reshape(y_pred, [B,N,N])` in loss |
| Loss stuck at 0.354 | Model predicts all zeros (class imbalance collapse) | Dynamic `pos_weight = neg/pos` per batch |
| `TypeError: LearningRateSchedule not settable` | `CosineDecayRestarts` + `ReduceLROnPlateau` conflict | Use plain float LR with `ReduceLROnPlateau` only |
| `TypeError: Could not locate class TransformerBlock` | Custom classes not in Keras registry on model load | Add `@register_keras_serializable()` + `get_config()` |
| NGL viewer blank / zero-size | Stage initialized before container is visible | Show container first, await two `requestAnimationFrame` calls, then create Stage |

---

## 📦 Dependencies

```
tensorflow >= 2.10
biopython
h5py
numpy
scikit-learn
matplotlib
scipy
tqdm
requests
fastapi          # web app only
uvicorn          # web app only
ViennaRNA        # system install — provides RNAfold binary
```

---

## 🔮 Future Work

- Train on larger RNA datasets (full RCSB PDB + Rfam)
- Replace tiling-based pairwise layer with axial attention (O(N) memory)
- Integrate ViennaRNA thermodynamic predictions as auxiliary loss
- Replace heuristic family classifier with Rfam covariance models (Infernal)
- Direct 3D coordinate prediction without RNAComposer intermediary

---

## 📚 References

1. Zuker & Stiegler (1981) — Minimum free energy RNA folding
2. Hofacker (2003) — ViennaRNA package
3. Vaswani et al. (2017) — Attention is all you need
4. Sato et al. (2021) — RNA secondary structure prediction with deep neural networks
5. Jumper et al. (2021) — AlphaFold
6. Rose & Hildebrand (2015) — NGL Viewer

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👩‍💻 Author

**Shaik Suhana**  
BTECH Computer Science Engineering (2023–2027)  


