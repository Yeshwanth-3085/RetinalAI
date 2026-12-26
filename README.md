<div align="center">

<img src="./static/favicon.svg" alt="RetinalAI Logo" width="72" height="72" />

# RetinalAI

**Multimodal Cardiovascular & Diabetic Risk Prediction from Retinal Fundus Images and Clinical Biomarkers**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.36%25-2ea44f)
![ROC AUC](https://img.shields.io/badge/ROC%20AUC-0.996%20%7C%200.987-0969da)

</div>

---

## Overview

**RetinalAI** is a deep-learning web application that predicts **Cardiovascular Disease** and **Diabetes** risk by fusing retinal fundus imagery with routine patient clinical parameters. Built on an **EfficientNet-B3 + Transformer Encoder + Attention-Gated Clinical Fusion** architecture, it pairs high-accuracy dual-head inference with **Grad-CAM** visual explainability in a clean, responsive local web interface.

### Key Capabilities

- **Single-Image Risk Analysis** — Upload any retinal fundus image alongside 6 clinical parameters (`BP`, `BMI`, `Glucose`, `Cholesterol`, `Age`, `Diabetes Status`) for instant dual-risk scoring and clinical risk stratification.
- **High-Speed Batch Mode & CSV Export** — Run batched forward-only inference (`batch_size=32`) over a clinical CSV and local image folder, filter/search results by risk tier, and export an enriched `<name>_predictions.csv`.
- **On-Demand Grad-CAM Explainability** — Inspect 4-panel visual explanations (*Original · Preprocessed · Heatmap · Overlay*) for any single prediction or individual batch row without slowing down batch runs.
- **Persistent Slide-Over History** — Automatically logs Single and Batch runs to a local SQLite database (`history_data/history.db`) with separated **Single Runs** / **Batch Runs** views that persist across browser reloads and server restarts.
- **CUDA & CPU Ready** — Automatically uses NVIDIA CUDA acceleration when available and falls back seamlessly to CPU.

---

## Model Architecture

```text
Retinal Fundus Image (224×224 RGB)                Clinical Biomarkers (6 features)
               │                                     [bp, bmi, glucose, chol, age, diabetes]
               ▼                                                    │
   EfficientNet-B3 Backbone                                         ▼
     (CNN Feature Maps: 1536-d)                        Clinical MLP (6 → 64 → 128)
               │                                                    │
               ▼                                                    │
   2-Layer Transformer Encoder                                      │
    (8 Heads · Global Mean Pool)                                    │
               │                                                    │
               └──────────────────────┬─────────────────────────────┘
                                      ▼
                        Concatenation (1536 + 128 = 1664-d)
                                      │
                                      ▼
                     Attention Gate (Linear → Tanh → Linear → Sigmoid)
                                      │
                                      ▼
                         Fusion Head (1664 → 256 · ReLU · Dropout)
                                      │
                         ┌────────────┴────────────┐
                         ▼                         ▼
               Cardiovascular Head          Diabetes Head
                 P(Heart Risk)             P(Diabetes Risk)
```

---

## Performance & Evaluation

Evaluated on the held-out test split (`N = 412` samples; overall combined test accuracy: **96.36%**, best validation accuracy: **96.48%**):

| Task | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cardiovascular Risk** | 96.84% | 95.39% | 96.03% | 95.71% | **0.9961** |
| **Diabetes Risk** | 95.87% | 97.77% | 96.01% | 96.88% | **0.9869** |

### Dataset & Synthetic Clinical Data

> [!NOTE]
> **Synthetic Clinical Biomarkers (`gen_csv.py`):** While the retinal fundus images originate from the **IDRiD (Indian Diabetic Retinopathy Image Dataset)**, the paired clinical tabular data and target risk labels are **synthetically generated — not real patient medical records**.
> Because public retinal datasets do not include paired metabolic panels or cardiovascular outcomes, [`gen_csv.py`](./gen_csv.py) generates physiological parameters (`bp`, `bmi`, `glucose`, `cholesterol`, `age`) from ranges conditioned on each image's Diabetic Retinopathy severity grade (`0`–`4`), derives `diabetes` (`glucose > 140`) and `label_diabetes` (`severity ≥ 1`), and assigns `label_heart` using clinical thresholds (`bp > 140` or `cholesterol > 240`).

| Split | Diabetes Normal | Diabetes Positive | Heart Normal | Heart Positive | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1,072 | 2,232 | 2,186 | 1,118 | **3,304** |
| **Validation** | 136 | 276 | 277 | 135 | **412** |
| **Test** | 136 | 276 | 261 | 151 | **412** |
| **Total** | **1,344** | **2,784** | **2,724** | **1,404** | **4,128** |

### Evaluation Curves & Confusion Matrices

| Cardiovascular ROC & Confusion Matrix | Diabetes ROC & Confusion Matrix |
| :---: | :---: |
| <img src="./results/roc_heart.png" width="380" alt="ROC Curve - Heart" /><br/><img src="./results/cm_heart.png" width="380" alt="Confusion Matrix - Heart" /> | <img src="./results/roc_diabetes.png" width="380" alt="ROC Curve - Diabetes" /><br/><img src="./results/cm_diabetes.png" width="380" alt="Confusion Matrix - Diabetes" /> |

| Training vs. Validation Accuracy | Training vs. Validation Loss |
| :---: | :---: |
| <img src="./results/accuracy_plot.png" width="380" alt="Training vs Validation Accuracy" /> | <img src="./results/loss_plot.png" width="380" alt="Training vs Validation Loss" /> |

---

## Getting Started

> [!IMPORTANT]
> **Download from [GitHub Releases](https://github.com/Yeshwanth-3085/RetinalAI/releases/latest) — NOT `Code → Download ZIP`!**
> Because the pre-trained model checkpoint (`multimodal_20261204-102712.pth`, ~165 MB) exceeds GitHub's 100 MB repository file limit, it cannot be stored directly in the repository branch and **will be missing** if you use `Code → Download ZIP`.
> - **Recommended:** Download the release directly from [**GitHub Releases**](https://github.com/Yeshwanth-3085/RetinalAI/releases/latest), and ensure `multimodal_20261204-102712.pth` is placed in the `RetinalAI/` root folder.
> - **Using `git clone`:** Clone the repo (`git clone https://github.com/Yeshwanth-3085/RetinalAI.git`), then download `multimodal_20261204-102712.pth` from the [**Latest Release**](https://github.com/Yeshwanth-3085/RetinalAI/releases/latest) assets into the `RetinalAI/` root directory.

### Prerequisites

- **Python 3.13**
- **Pre-trained Model Weights:** [`multimodal_20261204-102712.pth`](https://github.com/Yeshwanth-3085/RetinalAI/releases/latest) (~165 MB, placed in the project root)
- *(Optional)* NVIDIA GPU with CUDA 13.0 for hardware-accelerated inference and training

### Option A — One-Click Windows Setup & Launch (Recommended)

Double-click [`RetinalAI.bat`](./RetinalAI.bat):

- **First run (no `env/` folder yet):** Prompts you to choose **`[1] CPU Version`** or **`[2] GPU Version (CUDA 13.0)`**, automatically creates the `env` virtual environment, installs all required packages, and launches the app.
- **Subsequent runs (`env/` already set up):** Skips setup automatically, starts the FastAPI server, and opens **`http://127.0.0.1:8000`** in your default browser.

### Option B — Manual CLI Setup & Launch

```bash
# 1. Create and activate virtual environment (Windows)
python -m venv env
env\Scripts\activate

# 2. Install CPU dependencies (default)
pip install -r requirements.txt

# OR install GPU dependencies (CUDA 13.0)
pip install -r requirements-gpu.txt

# 3. Start the server (opens http://127.0.0.1:8000 automatically)
python run.py
```

---

## Usage

### 1. Single Prediction Mode
1. Drag & drop or browse for a retinal fundus image (`JPG` / `PNG`).
2. Enter the 6 clinical inputs:
   - **Blood Pressure** (`mmHg`), **BMI** (`kg/m²`), **Glucose** (`mg/dL`), **Cholesterol** (`mg/dL`), **Age** (`years`), and **Diabetes Status** (`0` or `1`).
3. Click **Run Prediction** to view animated risk bars, risk-tier badges (*Low Risk* `<30%`, *Moderate* `30–49%`, *High Risk* `≥50%`), and clinical guidance.
4. Click **GradCAM** to generate the 4-panel attention map.

### 2. Batch Run Mode
1. Switch to the **Batch Run** tab and upload a `.csv` file with required columns:
   ```csv
   image,bp,bmi,glucose,cholesterol,age,diabetes
   IDRiD_001_L20.jpg,158,31.9,214,275,62,1
   ```
2. Enter the corresponding images folder path (e.g., `demo` or `C:\path\to\images`) or click **Browse…** to pick a local directory.
3. Click **Run Batch Prediction**. Once complete:
   - Search by image name or filter by risk category (*High Risk*, *Cardiovascular High*, *Diabetes High*, *Errors*).
   - Click **GradCAM** on any row to inspect its attention map on demand.
   - Click **Export Predictions CSV** to download `<csv_name>_predictions.csv` with appended columns: `pred_heart_prob`, `pred_heart`, `heart_risk`, `pred_diabetes_prob`, `pred_diabetes`, `diabetes_risk`.

### 3. Persistent History Sidebar
- Click **History** in the top-right header to open the slide-over drawer.
- Switch between **Single Runs** and **Batch Runs** to reload past predictions, re-open full batch tables, download exported CSVs, or generate Grad-CAM visualizations—even after restarting the server.

---

## API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the web UI (`static/index.html`) |
| `POST` | `/predict` | Single-image + 6 clinical parameters risk prediction (auto-saved to history) |
| `POST` | `/gradcam_file` | Generates 4-panel base64 PNG Grad-CAM output for an uploaded image + parameters |
| `GET` | `/browse_folder` | Opens native OS directory picker for selecting a local batch images folder |
| `POST` | `/batch_predict` | Runs batched inference over an uploaded CSV and local `image_dir` |
| `POST` | `/batch_gradcam` | Generates on-demand Grad-CAM for a specific batch row |
| `GET` | `/batch_export/{batch_id}` | Downloads the enriched batch predictions CSV |
| `GET` | `/history` | Lists persisted Single and Batch prediction runs |
| `GET` | `/history/single/{run_id}` | Retrieves a saved single prediction record (`.../image` & `.../gradcam` also available) |
| `GET` | `/history/batch/{batch_id}` | Retrieves full stored batch summary and row results |
| `DELETE` | `/history/{mode}/{item_id}` | Deletes a single history item or clears a history tab (`/history/{mode}`) |

---

## Project Structure

```text
RetinalAI/
├── backend.py                        # FastAPI server, MultimodalModel, Grad-CAM & SQLite history
├── run.py                            # Uvicorn launcher with auto-browser startup
├── RetinalAI.bat                     # One-click Windows setup (CPU/GPU) & server launcher
├── multimodal_20261204-102712.pth    # Pre-trained weights (~165 MB — download from GitHub Releases)
├── static/
│   ├── index.html                    # Responsive single-page frontend (light/dark themes)
│   └── favicon.svg                   # Application icon
├── train_multimodal.py               # Multimodal model training pipeline (AMP + CosineAnnealingLR)
├── gen_csv.py                        # Synthetic clinical biomarker & label generator (from DR severity)
├── demo_split.py                     # Sample dataset builder for demo/ and demo.csv
├── results.py                        # Test-set evaluation (Confusion Matrix, ROC, Metrics plots)
├── plot.py                           # Training vs. Validation accuracy & loss curve generator
├── data_distribution.py              # Dataset class distribution table & charts
├── demo/ & demo.csv                  # Sample retinal images and clinical CSV for quick testing
├── results/                          # Saved evaluation charts and metrics CSVs
├── history_data/                     # Runtime SQLite history DB, thumbnails & exported CSVs
├── requirements.txt                  # Python dependencies (CPU)
└── requirements-gpu.txt              # Python dependencies (CUDA 13.0)
```

### Optional: Retraining & Regenerating Plots

```bash
# Retrain multimodal model (saves new multimodal_<timestamp>.pth checkpoint)
python train_multimodal.py

# Regenerate test metrics, training curves, and dataset distribution plots in results/
python results.py
python plot.py
python data_distribution.py
```
> If you train a new `.pth` checkpoint, update `MODEL_FILENAME` in [`backend.py`](./backend.py) to load your new weights.

---

## Disclaimer

> **Research & Educational Use Only:** RetinalAI is an academic research prototype trained on retinal fundus images paired with **synthetically generated** clinical parameters, and is **not** a certified medical device. Predictions and Grad-CAM visualizations must not be used for clinical diagnosis or patient treatment decisions.
