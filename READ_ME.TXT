RETINALAI — MULTIMODAL DISEASE RISK PREDICTION SYSTEM

This application predicts cardiovascular and diabetic risk using retinal fundus images combined with clinical parameters.
It supports interactive single-image analysis, high-speed batch CSV prediction with CSV export, on-demand Grad-CAM explainability, and persistent local prediction history.

---

NOTE:

- IMPORTANT — Download from GitHub Releases (NOT "Code -> Download ZIP"):
  Because the pre-trained model (multimodal_20261204-102712.pth, ~165 MB) exceeds GitHub's 100 MB repository file limit, it is NOT included in a direct "Code -> Download ZIP" download from the repository branch.
  Please download from GitHub Releases instead:
  https://github.com/Yeshwanth-3085/RetinalAI/releases
  (If you cloned the repository via Git, download multimodal_20261204-102712.pth from the Latest Release assets and place it in the RetinalAI root directory.)
- Do NOT modify or move core project files. Keep the folder structure intact.

Environment Info:

- Automatically uses CUDA GPU acceleration when available, with seamless CPU fallback.
- Python 3.13 is required.

---

1. ENVIRONMENT SETUP

---

Create a virtual environment:

Windows:
python -m venv env
env\Scripts\activate

Install dependencies:

CPU version:
pip install -r requirements.txt

GPU version (requires CUDA 13.0):
pip install -r requirements-gpu.txt

---

2. TRAINING (OPTIONAL)

---

To retrain the model:

python train_multimodal.py

This will generate a new .pth checkpoint file (update MODEL_FILENAME in backend.py if you want the server to use a newly trained checkpoint).

NOTE:
Training is optional. Pre-trained model weights (multimodal_20261204-102712.pth) are provided via GitHub Releases and already configured in backend.py.

---

3. DATA & MODEL SETUP

---

Ensure the following files/folders exist in the project directory:

- multimodal_20261204-102712.pth
  → Pre-trained multimodal model weights (~165 MB; EfficientNet-B3 + Transformer + Clinical Attention Fusion)
  → Download from GitHub Releases (https://github.com/Yeshwanth-3085/RetinalAI/releases) and place in the project root folder (not included in direct repo ZIP downloads)

- static/
  → Contains index.html and favicon.svg

- demo/ & demo.csv (Optional sample data)
  → Sample retinal fundus images and clinical CSV for testing Single or Batch mode

- IDRiD_Dataset/ (Optional, for training & evaluation scripts)
  → Contains train, val, and test images and CSV files

- history_data/ (Auto-generated at runtime)
  → Stores SQLite prediction history (history.db), single-run image thumbnails, and exported batch CSVs across restarts

---

4. RUNNING THE APPLICATION

---

Option 1 - Using Batch Script (Recommended)

A ready-to-use batch script is provided for quick execution.

Double-click RetinalAI.bat

This will:

- Start the FastAPI server automatically
- Open the web interface in your default browser

Option 2 - Using Python (Manual, with env activated)

Run:

python run.py

This will:

- Start the FastAPI backend (http://127.0.0.1:8000)
- Automatically open the application in your browser

Important Notes:

- Ensure the virtual environment (env) is already created
- If not, complete Step 1 (Environment Setup) first
- Always run from inside the project directory

---

5. USAGE GUIDE

---

Mode 1 — Single Prediction:

- Upload any retinal fundus image (PNG, JPG)
- Enter the 6 clinical parameters:
  • Blood Pressure (mmHg)
  • BMI (kg/m²)
  • Glucose (mg/dL)
  • Cholesterol (mg/dL)
  • Age (years)
  • Diabetes Status (0 = Non-diabetic, 1 = Diabetic / Elevated)
- Click "Run Prediction" to view:
  • Cardiovascular & Diabetes risk scores (%)
  • Risk category badges (Low Risk / Moderate / High Risk) & clinical guidance
  • On-demand "GradCAM" 4-panel visualization (Original, Preprocessed, Heatmap, Overlay)

Mode 2 — Batch Run:

- Switch to the "Batch Run" tab
- Upload a clinical CSV file containing columns:
  image, bp, bmi, glucose, cholesterol, age, diabetes
- Enter the corresponding images folder path (e.g. demo or C:\path\to\images) or click "Browse…" to pick a local folder
- Click "Run Batch Prediction" (runs fast batched forward-only inference without Grad-CAM overhead)
- Filter/search results, click "GradCAM" on any individual row on demand, and click "Export Predictions CSV" to download the enriched CSV with appended columns:
  pred_heart_prob, pred_heart, heart_risk, pred_diabetes_prob, pred_diabetes, diabetes_risk

Prediction History Sidebar:

- Click "History" in the top-right header to open the slide-over history drawer on demand
- Toggle between "Single Runs" and "Batch Runs"
- Click any past Single run to restore its image preview, clinical inputs, risk chart, and Grad-CAM
- Click any past Batch run to reload its summary stats, searchable results table, per-row Grad-CAM, and CSV export
- History persists locally on disk even after closing the browser or restarting the server

---

6. MODEL EVALUATION & RESULTS

---

To regenerate evaluation plots and dataset summaries:

python results.py
python plot.py
python data_distribution.py

Evaluation outputs are saved in the "results/" folder:

- Confusion Matrix (Heart & Diabetes)
- Accuracy, Precision, Recall, F1-score bar charts
- ROC Curve with AUC score
- Training vs Validation Accuracy & Loss graphs
- Dataset distribution graphs and summary table

These outputs can be directly used in research papers and reports.

---

7. PERFORMANCE & FEATURES

---

Model Performance:

- Validation Accuracy : 96.48%
- Test Accuracy       : 96.36% (Cardiovascular: 96.84%, Diabetes: 95.87%)
- ROC AUC Score       : 0.9961 (Cardiovascular), 0.9869 (Diabetes)

Key Features:

- Single-image prediction with user-supplied clinical parameters
- High-speed batch CSV + folder prediction with enriched CSV export
- Persistent on-demand History sidebar (separated Single & Batch history across restarts)
- Multimodal attention-based fusion (EfficientNet-B3 + Transformer + Clinical Net)
- Dual disease risk prediction (Cardiovascular disease & Diabetes)
- On-demand Grad-CAM explainability (Original, Preprocessed, Heatmap, Overlay)
- Modern responsive UI with dark/light mode

---

NOTES

---

- This system is intended for research and educational use only.
- It is NOT a medical diagnostic tool.
- Do NOT use results for real clinical decision-making.

---