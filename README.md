# Adaptive ViT–Mamba Based Delineator Framework

Official implementation of **Adaptive ViT–Mamba Based Delineator Framework for Multimodal Industrial Anomaly Detection Using Synthetic Defect Generation**.

---

## Overview

This framework performs multimodal (2D RGB + 3D XYZ) industrial anomaly detection under an unsupervised one-class setting using:
- **ViT Encoder (`vit_encoder.py`)**: Extracts global 2D photometric features (`768-D`) from RGB images using a pretrained Vision Transformer (`vit_base_patch16_224`).
- **Mamba 3D Encoder (`mamba_encoder.py`)**: Models 3D spatial coordinate grids `(X, Y, Z)` into `256-D` geometric representations.
- **Adaptive Cross-Modal Fusion (`adaptive_fusion.py`)**: Dynamically computes sample-conditioned softmax weights `[w_RGB, w_XYZ]` to suppress noisy or degraded sensor modalities.
- **Synthetic Defect Generator (`synthetic_defects.py`, `synthetic_dataset.py`)**: Procedurally synthesizes realistic pseudo-negative defects (`stain`, `scratch`, `abrasion`) on nominal samples.
- **Deep SVDD Delineator (`anomaly_detector.py`)**: Enforces compact category-specific hypersphere boundaries around nominal representations with margin separation for synthetic anomalies.
- **Web Dashboard (`app.py`)**: Flask-based interactive inference UI displaying modality weights, anomaly scores, and thresholds.

---

## Project Structure

```text
├── adaptive_fusion.py        # Adaptive Cross-Modal Fusion module
├── anomaly_detector.py       # Category-specific Deep SVDD detector
├── app.py                    # Flask inference & visualization dashboard
├── dataset_loader.py         # Multimodal RGB + XYZ dataset loader
├── evaluate.py               # Single-category evaluation script
├── mamba_encoder.py          # 3D geometric encoder
├── synthetic_dataset.py      # Dataset wrapper with synthetic defect generation
├── synthetic_defects.py      # Procedural RGB & 3D defect synthesis
├── train_multicategory.py    # Multi-category training & evaluation pipeline
├── train_pipeline.py         # Single-category training pipeline
├── vit_encoder.py            # 2D ViT photometric encoder
├── templates/index.html      # Dashboard frontend HTML
├── static/                   # Dashboard CSS & JS assets
├── results/                  # Saved evaluation JSON metrics
└── generated_defects/        # Sample synthetic defect visualizations
```

---

## Prerequisites & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ManushriManavalane/Adaptive-VIT-Mamba-Delineator.git
   cd Adaptive-VIT-Mamba-Delineator
   ```

2. **Create a Python virtual environment (Python 3.10+ recommended):**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install torch torchvision timm numpy pillow scikit-learn flask imageio
   ```
   *(For GPU acceleration, install the CUDA-enabled PyTorch build matching your system.)*

4. **Prepare Dataset:**
   Download **MVTec 3D-AD** and/or **MVTec AD** and pass the dataset path via `--dataset-root` when training or evaluating.

---

## How to Run

### 1. Train (Single Category)
Train the Adaptive Fusion + Deep SVDD pipeline on a single category (e.g., `cable_gland`):
```bash
python train_pipeline.py \
  --dataset-root "/path/to/Dataset1" \
  --category cable_gland \
  --defect-type scratch \
  --epochs 50 \
  --batch-size 8 \
  --device cuda \
  --checkpoint checkpoints/train_pipeline.pt
```

### 2. Train (Multi-Category)
Train across multiple industrial categories simultaneously (`train_multicategory.py`):
```bash
python train_multicategory.py --dataset-root "/path/to/Dataset1" --device cuda
```

### 3. Evaluate on Test Data
Evaluate a trained checkpoint on real test samples:
```bash
python evaluate.py \
  --dataset-root "/path/to/Dataset1" \
  --category cable_gland \
  --checkpoint checkpoints/train_pipeline.pt \
  --output results/evaluation_results.json \
  --device cpu
```

### 4. Run Unit Tests
Verify individual modules and inference pipeline:
```bash
python -m unittest discover -s . -p "test_*.py"
```

### 5. Launch the Web Dashboard
Ensure a trained checkpoint exists at `checkpoints/train_pipeline_all_categories.pt` (or `checkpoints/train_pipeline_scratch3d.pt` / `checkpoints/train_pipeline.pt`), then run:
```bash
python app.py
```
Open your browser and navigate to **http://127.0.0.1:5000**.
