from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
import base64
import datetime
import io
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import threading
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchvision import models, transforms


BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else BASE_DIR
)
HISTORY_DIR = os.path.join(DATA_DIR, "history_data")
SINGLE_HISTORY_DIR = os.path.join(HISTORY_DIR, "single")
EXPORT_HISTORY_DIR = os.path.join(HISTORY_DIR, "exports")
HISTORY_DB_PATH = os.path.join(HISTORY_DIR, "history.db")

MODEL_FILENAME = "multimodal_20261204-102712.pth"
BATCH_INFERENCE_SIZE = 32
MAX_STORED_BATCHES = 10
REQUIRED_BATCH_COLUMNS = ["image", "bp", "bmi", "glucose", "cholesterol", "age", "diabetes"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def resource_path(path: str) -> str:
    return os.path.join(BASE_DIR, path)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b3(weights=None)
        self.cnn_features = backbone.features
        self.embed_dim = 1536

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.clinical_net = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        fusion_dim = self.embed_dim + 128

        self.attention = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.Tanh(),
            nn.Linear(128, fusion_dim),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4)
        )

        self.out_heart = nn.Linear(256, 1)
        self.out_diabetes = nn.Linear(256, 1)

    def forward(self, image, clinical):
        x = self.cnn_features(image)
        b, c, _, _ = x.shape

        x = x.view(b, c, -1).permute(0, 2, 1)
        x = self.transformer(x)
        x = x.mean(dim=1)

        clinical_feat = self.clinical_net(clinical)

        combined = torch.cat([x, clinical_feat], dim=1)
        weights = self.attention(combined)
        combined = combined * weights

        fused = self.fusion(combined)

        return self.out_heart(fused), self.out_diabetes(fused)


model: MultimodalModel | None = None
model_lock = threading.Lock()
inference_lock = threading.Lock()
batch_store: OrderedDict[str, dict] = OrderedDict()
batch_store_lock = threading.Lock()
db_lock = threading.Lock()


@contextmanager
def get_db():
    os.makedirs(SINGLE_HISTORY_DIR, exist_ok=True)
    os.makedirs(EXPORT_HISTORY_DIR, exist_ok=True)
    conn = sqlite3.connect(HISTORY_DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_history_db() -> None:
    with db_lock, get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS single_history (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                image_name TEXT NOT NULL,
                saved_image_file TEXT NOT NULL,
                bp REAL NOT NULL,
                bmi REAL NOT NULL,
                glucose REAL NOT NULL,
                cholesterol REAL NOT NULL,
                age REAL NOT NULL,
                clinical_diabetes INTEGER NOT NULL,
                age_group TEXT NOT NULL,
                heart REAL NOT NULL,
                diabetes REAL NOT NULL,
                pred_heart INTEGER NOT NULL,
                pred_diabetes INTEGER NOT NULL,
                heart_risk TEXT NOT NULL,
                diabetes_risk TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS batch_history (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                csv_filename TEXT NOT NULL,
                export_filename TEXT NOT NULL,
                saved_csv_file TEXT NOT NULL,
                image_dir TEXT NOT NULL,
                total INTEGER NOT NULL,
                succeeded INTEGER NOT NULL,
                failed INTEGER NOT NULL,
                summary_json TEXT NOT NULL,
                results_json TEXT NOT NULL
            )
            """
        )


init_history_db()


def get_model() -> MultimodalModel:
    global model
    if model is None:
        with model_lock:
            if model is None:
                print(f"Loading model '{MODEL_FILENAME}'...")
                loaded = MultimodalModel()
                state_dict = torch.load(resource_path(MODEL_FILENAME), map_location=device)
                loaded.load_state_dict(state_dict)
                loaded.to(device)
                loaded.eval()
                model = loaded
                print(f"Model '{MODEL_FILENAME}' loaded successfully.")
    return model


def preload_model() -> None:
    try:
        get_model()
    except Exception as exc:
        print(f"Model preload error: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=preload_model, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)

app.mount("/static", StaticFiles(directory=resource_path("static"), html=True), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def get_age_group(age: float) -> str:
    if age < 30:
        return "Young"
    if age < 50:
        return "Middle-aged"
    return "Senior"


def get_risk_level(prob: float) -> str:
    pct = round(prob * 100)
    if pct >= 50:
        return "High Risk"
    if pct >= 30:
        return "Moderate"
    return "Low Risk"


def validate_clinical_params(
    bp: float,
    bmi: float,
    glucose: float,
    cholesterol: float,
    age: float,
    diabetes: float,
) -> tuple[float, float, float, float, float, int]:
    values = {
        "bp": bp,
        "bmi": bmi,
        "glucose": glucose,
        "cholesterol": cholesterol,
        "age": age,
        "diabetes": diabetes,
    }
    parsed: dict[str, float] = {}
    for name, raw in values.items():
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{name}': {raw}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Missing or non-finite value for '{name}'")
        parsed[name] = val

    for pos_field in ("bp", "bmi", "glucose", "cholesterol"):
        if parsed[pos_field] <= 0:
            raise ValueError(f"'{pos_field}' must be greater than 0")

    if parsed["age"] < 0:
        raise ValueError("'age' cannot be negative")

    if parsed["diabetes"] not in (0.0, 1.0):
        raise ValueError("'diabetes' must be 0 or 1")

    return (
        parsed["bp"],
        parsed["bmi"],
        parsed["glucose"],
        parsed["cholesterol"],
        parsed["age"],
        int(parsed["diabetes"]),
    )


def resolve_folder_path(folder_input: str) -> str:
    cleaned = folder_input.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Images folder path cannot be empty")

    expanded = os.path.expanduser(cleaned)
    if os.path.isabs(expanded):
        candidate = os.path.abspath(expanded)
    else:
        cwd_candidate = os.path.abspath(expanded)
        proj_candidate = os.path.abspath(resource_path(expanded))
        candidate = cwd_candidate if os.path.isdir(cwd_candidate) else proj_candidate

    if not os.path.isdir(candidate):
        raise ValueError(f"Images folder not found: {cleaned}")

    return candidate


def resolve_image_in_folder(image_dir: str, image_ref: str) -> str:
    raw_name = str(image_ref).strip().strip('"').strip("'")
    if not raw_name or raw_name.lower() == "nan":
        raise ValueError("Image filename is empty")

    base_dir = os.path.abspath(image_dir)
    candidates = [
        os.path.abspath(os.path.join(base_dir, raw_name)),
        os.path.abspath(os.path.join(base_dir, os.path.basename(raw_name))),
    ]

    if not os.path.splitext(raw_name)[1]:
        for ext in IMAGE_EXTENSIONS:
            candidates.append(os.path.abspath(os.path.join(base_dir, raw_name + ext)))

    for path in candidates:
        try:
            if os.path.commonpath([base_dir, path]) != base_dir:
                raise ValueError(f"Image path escapes selected folder: {raw_name}")
        except ValueError as exc:
            raise ValueError(f"Invalid image path: {raw_name}") from exc

        if os.path.isfile(path):
            return path

    raise FileNotFoundError(f"Image not found in folder: {raw_name}")


def load_rgb_image_bytes(contents: bytes) -> Image.Image:
    with Image.open(io.BytesIO(contents)) as raw_img:
        return raw_img.convert("RGB")


def load_rgb_image_path(path: str) -> Image.Image:
    with Image.open(path) as raw_img:
        return raw_img.convert("RGB")


def process_single(
    image: Image.Image,
    bp: float,
    bmi: float,
    glucose: float,
    cholesterol: float,
    age: float,
    diabetes: float,
) -> tuple[float, float]:
    mdl = get_model()
    img_tensor = transform(image).unsqueeze(0).to(device)
    clinical = torch.tensor(
        [[bp, bmi, glucose, cholesterol, age, diabetes]],
        dtype=torch.float32,
        device=device,
    )

    with inference_lock, torch.inference_mode():
        h, d = mdl(img_tensor, clinical)

    return torch.sigmoid(h).item(), torch.sigmoid(d).item()


def process_batch_tensors(
    image_tensors: list[torch.Tensor],
    clinical_rows: list[list[float]],
) -> list[tuple[float, float]]:
    if not image_tensors:
        return []

    mdl = get_model()
    predictions: list[tuple[float, float]] = []

    with inference_lock, torch.inference_mode():
        for start in range(0, len(image_tensors), BATCH_INFERENCE_SIZE):
            end = start + BATCH_INFERENCE_SIZE
            batch_imgs = torch.stack(image_tensors[start:end]).to(device)
            batch_clin = torch.tensor(
                clinical_rows[start:end],
                dtype=torch.float32,
                device=device,
            )
            out_h, out_d = mdl(batch_imgs, batch_clin)
            probs_h = torch.sigmoid(out_h).squeeze(-1).cpu().tolist()
            probs_d = torch.sigmoid(out_d).squeeze(-1).cpu().tolist()
            if isinstance(probs_h, float):
                probs_h = [probs_h]
                probs_d = [probs_d]
            predictions.extend(zip(probs_h, probs_d))

    return predictions


def generate_gradcam(
    image: Image.Image,
    bp: float,
    bmi: float,
    glucose: float,
    cholesterol: float,
    age: float,
    diabetes: float,
) -> np.ndarray | None:
    mdl = get_model()
    img_tensor = transform(image).unsqueeze(0).to(device)
    clinical = torch.tensor(
        [[bp, bmi, glucose, cholesterol, age, diabetes]],
        dtype=torch.float32,
        device=device,
    )

    captured: dict[str, torch.Tensor] = {}

    def scoped_forward_hook(_module, _inp, output):
        captured["fmap"] = output
        output.register_hook(lambda grad: captured.__setitem__("grads", grad))

    with inference_lock:
        mdl.zero_grad(set_to_none=True)
        hook_handle = mdl.cnn_features.register_forward_hook(scoped_forward_hook)
        try:
            h, d = mdl(img_tensor, clinical)
            target = h if h.item() > d.item() else d
            target.backward()
        finally:
            hook_handle.remove()

    grads = captured.get("grads")
    fmap = captured.get("fmap")
    if grads is None or fmap is None:
        return None

    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * fmap, dim=1).squeeze()
    cam = torch.relu(cam).detach().cpu().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    return cam


def overlay_heatmap(image: Image.Image, cam: np.ndarray) -> np.ndarray:
    resized = image.resize((224, 224))
    image_np = np.array(resized)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

    mask = cam > 0.6
    mask = np.stack([mask] * 3, axis=-1)
    overlay[~mask] = overlay[~mask] * 0.6

    return overlay


def get_true_preprocessed_image(image: Image.Image) -> np.ndarray:
    tensor = transform(image)
    img = tensor.cpu().numpy().transpose(1, 2, 0)

    img = np.clip(img, 0, 1)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)

    return img


def encode_png_base64(bgr_img: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode GradCAM image")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def build_gradcam_payload(
    image: Image.Image,
    bp: float,
    bmi: float,
    glucose: float,
    cholesterol: float,
    age: float,
    diabetes: int,
) -> dict[str, str]:
    heart, diabetes_prob = process_single(image, bp, bmi, glucose, cholesterol, age, diabetes)
    lower_risk = max(heart, diabetes_prob) < 0.1

    cam = generate_gradcam(image, bp, bmi, glucose, cholesterol, age, diabetes)
    if cam is None:
        raise RuntimeError("GradCAM failed")

    if lower_risk:
        cam = np.zeros_like(cam)

    size = (224, 224)

    original_np = np.array(image.resize(size))
    original_bgr = cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR)

    preprocessed_np = get_true_preprocessed_image(image)
    preprocessed_bgr = cv2.cvtColor(preprocessed_np, cv2.COLOR_RGB2BGR)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, size)

    overlay = overlay_heatmap(image, cam)
    overlay = cv2.resize(overlay, size)

    return {
        "original": encode_png_base64(original_bgr),
        "preprocessed": encode_png_base64(preprocessed_bgr),
        "heatmap": encode_png_base64(heatmap),
        "overlay": encode_png_base64(overlay),
    }


def save_batch_session(batch_id: str, session_data: dict) -> None:
    with batch_store_lock:
        batch_store[batch_id] = session_data
        batch_store.move_to_end(batch_id)
        while len(batch_store) > MAX_STORED_BATCHES:
            batch_store.popitem(last=False)


def get_batch_session(batch_id: str) -> dict | None:
    with batch_store_lock:
        return batch_store.get(batch_id)


def sanitize_download_filename(filename: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._ -]', '_', os.path.basename(filename or "predictions.csv")).strip()
    return cleaned or "predictions.csv"


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def format_single_history_row(row: sqlite3.Row) -> dict:
    run_id = row["id"]
    return {
        "id": run_id,
        "created_at": row["created_at"],
        "image_name": row["image_name"],
        "image_url": f"/history/single/{run_id}/image",
        "bp": row["bp"],
        "bmi": row["bmi"],
        "glucose": row["glucose"],
        "cholesterol": row["cholesterol"],
        "age": row["age"],
        "clinical_diabetes": row["clinical_diabetes"],
        "age_group": row["age_group"],
        "heart": row["heart"],
        "diabetes": row["diabetes"],
        "pred_heart": row["pred_heart"],
        "pred_diabetes": row["pred_diabetes"],
        "heart_risk": row["heart_risk"],
        "diabetes_risk": row["diabetes_risk"],
    }


def record_single_history(
    image: Image.Image,
    image_name: str,
    payload: dict,
) -> tuple[str, str]:
    run_id = uuid.uuid4().hex
    created_at = now_iso()
    saved_image_file = f"{run_id}.png"
    os.makedirs(SINGLE_HISTORY_DIR, exist_ok=True)
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    resized.save(os.path.join(SINGLE_HISTORY_DIR, saved_image_file), format="PNG")

    with db_lock, get_db() as conn:
        conn.execute(
            """
            INSERT INTO single_history (
                id, created_at, image_name, saved_image_file,
                bp, bmi, glucose, cholesterol, age, clinical_diabetes, age_group,
                heart, diabetes, pred_heart, pred_diabetes, heart_risk, diabetes_risk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                image_name,
                saved_image_file,
                payload["bp"],
                payload["bmi"],
                payload["glucose"],
                payload["cholesterol"],
                payload["age"],
                payload["clinical_diabetes"],
                payload["age_group"],
                payload["heart"],
                payload["diabetes"],
                payload["pred_heart"],
                payload["pred_diabetes"],
                payload["heart_risk"],
                payload["diabetes_risk"],
            ),
        )
    return run_id, created_at


def record_batch_history(
    batch_id: str,
    csv_filename: str,
    export_filename: str,
    export_csv_bytes: bytes,
    image_dir: str,
    total: int,
    succeeded: int,
    failed: int,
    summary: dict,
    results: list[dict],
) -> str:
    created_at = now_iso()
    saved_csv_file = f"{batch_id}.csv"
    os.makedirs(EXPORT_HISTORY_DIR, exist_ok=True)
    with open(os.path.join(EXPORT_HISTORY_DIR, saved_csv_file), "wb") as csv_out:
        csv_out.write(export_csv_bytes)

    with db_lock, get_db() as conn:
        conn.execute(
            """
            INSERT INTO batch_history (
                id, created_at, csv_filename, export_filename, saved_csv_file,
                image_dir, total, succeeded, failed, summary_json, results_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                created_at,
                csv_filename,
                export_filename,
                saved_csv_file,
                image_dir,
                total,
                succeeded,
                failed,
                json.dumps(summary),
                json.dumps(results),
            ),
        )
    return created_at


def safe_remove_file(path: str) -> None:
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


class BatchGradcamRequest(BaseModel):
    batch_id: str | None = None
    row_index: int | None = None
    image_dir: str | None = None
    image: str | None = None
    bp: float | None = None
    bmi: float | None = None
    glucose: float | None = None
    cholesterol: float | None = None
    age: float | None = None
    diabetes: float | None = None


@app.get("/")
def serve_index():
    return FileResponse(resource_path("static/index.html"))


@app.get("/favicon.ico")
def serve_favicon():
    return FileResponse(resource_path("static/favicon.svg"))


@app.get("/browse_folder")
def browse_folder():
    script = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "selected = filedialog.askdirectory(title='Select Retinal Images Folder')\n"
        "root.destroy()\n"
        "print(selected or '', end='')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return {"error": proc.stderr.strip() or "Folder picker failed"}
        folder = proc.stdout.strip()
        return {"folder": os.path.normpath(folder) if folder else ""}
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    bp: float = Form(...),
    bmi: float = Form(...),
    glucose: float = Form(...),
    cholesterol: float = Form(...),
    age: float = Form(...),
    diabetes: float = Form(...),
):
    try:
        bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v = validate_clinical_params(
            bp, bmi, glucose, cholesterol, age, diabetes
        )
        contents = await file.read()
        image = load_rgb_image_bytes(contents)

        heart, diabetes_prob = process_single(
            image, bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v
        )

        image_name = os.path.basename(file.filename or "uploaded_image.png")
        result_payload = {
            "heart": heart,
            "diabetes": diabetes_prob,
            "pred_heart": 1 if heart >= 0.5 else 0,
            "pred_diabetes": 1 if diabetes_prob >= 0.5 else 0,
            "heart_risk": get_risk_level(heart),
            "diabetes_risk": get_risk_level(diabetes_prob),
            "bp": bp_v,
            "bmi": bmi_v,
            "glucose": glucose_v,
            "cholesterol": chol_v,
            "age": age_v,
            "clinical_diabetes": diab_v,
            "age_group": get_age_group(age_v),
            "image_name": image_name,
        }

        try:
            history_id, created_at = record_single_history(image, image_name, result_payload)
            result_payload["history_id"] = history_id
            result_payload["created_at"] = created_at
            result_payload["image_url"] = f"/history/single/{history_id}/image"
        except Exception as hist_exc:
            print("Single history save error:", hist_exc)

        return result_payload
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/gradcam_file")
async def gradcam_file(
    file: UploadFile = File(...),
    bp: float = Form(...),
    bmi: float = Form(...),
    glucose: float = Form(...),
    cholesterol: float = Form(...),
    age: float = Form(...),
    diabetes: float = Form(...),
):
    try:
        bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v = validate_clinical_params(
            bp, bmi, glucose, cholesterol, age, diabetes
        )
        contents = await file.read()
        image = load_rgb_image_bytes(contents)
        return build_gradcam_payload(image, bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v)
    except Exception as exc:
        print("GradCAM file error:", exc)
        return {"error": str(exc)}


@app.post("/batch_predict")
async def batch_predict(
    csv_file: UploadFile = File(...),
    image_dir: str = Form(...),
):
    try:
        resolved_dir = resolve_folder_path(image_dir)
        csv_bytes = await csv_file.read()
        if not csv_bytes:
            return {"error": "Uploaded CSV file is empty"}

        df = pd.read_csv(io.BytesIO(csv_bytes))
        df.columns = [str(col).strip() for col in df.columns]

        missing_cols = [col for col in REQUIRED_BATCH_COLUMNS if col not in df.columns]
        if missing_cols:
            return {
                "error": f"CSV is missing required columns: {', '.join(missing_cols)}"
            }

        if df.empty:
            return {"error": "CSV contains no rows"}

        valid_indices: list[int] = []
        valid_tensors: list[torch.Tensor] = []
        valid_clinical: list[list[float]] = []
        validated_rows: dict[int, dict] = {}
        row_errors: dict[int, str] = {}

        for row_idx, (_, row) in enumerate(df.iterrows()):
            try:
                bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v = validate_clinical_params(
                    row["bp"],
                    row["bmi"],
                    row["glucose"],
                    row["cholesterol"],
                    row["age"],
                    row["diabetes"],
                )
                img_path = resolve_image_in_folder(resolved_dir, row["image"])
                image = load_rgb_image_path(img_path)
                img_tensor = transform(image)

                valid_indices.append(row_idx)
                valid_tensors.append(img_tensor)
                valid_clinical.append([bp_v, bmi_v, glucose_v, chol_v, age_v, float(diab_v)])
                validated_rows[row_idx] = {
                    "image": str(row["image"]).strip(),
                    "image_path": img_path,
                    "bp": bp_v,
                    "bmi": bmi_v,
                    "glucose": glucose_v,
                    "cholesterol": chol_v,
                    "age": age_v,
                    "diabetes": diab_v,
                }
            except Exception as exc:
                row_errors[row_idx] = str(exc)

        batch_preds = process_batch_tensors(valid_tensors, valid_clinical)
        preds_by_idx = dict(zip(valid_indices, batch_preds))

        pred_heart_probs: list[float | None] = []
        pred_hearts: list[int | None] = []
        heart_risks: list[str | None] = []
        pred_diab_probs: list[float | None] = []
        pred_diabs: list[int | None] = []
        diab_risks: list[str | None] = []
        error_col: list[str] = []
        results: list[dict] = []

        summary = {
            "heart_high": 0,
            "heart_moderate": 0,
            "heart_low": 0,
            "diabetes_high": 0,
            "diabetes_moderate": 0,
            "diabetes_low": 0,
        }

        for row_idx, (_, row) in enumerate(df.iterrows()):
            image_name = str(row["image"]).strip()
            if row_idx in preds_by_idx:
                h_prob, d_prob = preds_by_idx[row_idx]
                h_prob_r = round(h_prob, 4)
                d_prob_r = round(d_prob, 4)
                h_bin = 1 if h_prob >= 0.5 else 0
                d_bin = 1 if d_prob >= 0.5 else 0
                h_risk = get_risk_level(h_prob)
                d_risk = get_risk_level(d_prob)

                if h_risk == "High Risk":
                    summary["heart_high"] += 1
                elif h_risk == "Moderate":
                    summary["heart_moderate"] += 1
                else:
                    summary["heart_low"] += 1

                if d_risk == "High Risk":
                    summary["diabetes_high"] += 1
                elif d_risk == "Moderate":
                    summary["diabetes_moderate"] += 1
                else:
                    summary["diabetes_low"] += 1

                pred_heart_probs.append(h_prob_r)
                pred_hearts.append(h_bin)
                heart_risks.append(h_risk)
                pred_diab_probs.append(d_prob_r)
                pred_diabs.append(d_bin)
                diab_risks.append(d_risk)
                error_col.append("")

                vrow = validated_rows[row_idx]
                results.append({
                    "row_index": row_idx,
                    "image": vrow["image"],
                    "status": "ok",
                    "bp": vrow["bp"],
                    "bmi": vrow["bmi"],
                    "glucose": vrow["glucose"],
                    "cholesterol": vrow["cholesterol"],
                    "age": vrow["age"],
                    "clinical_diabetes": vrow["diabetes"],
                    "age_group": get_age_group(vrow["age"]),
                    "heart": h_prob,
                    "diabetes": d_prob,
                    "pred_heart_prob": h_prob_r,
                    "pred_heart": h_bin,
                    "heart_risk": h_risk,
                    "pred_diabetes_prob": d_prob_r,
                    "pred_diabetes": d_bin,
                    "diabetes_risk": d_risk,
                })
            else:
                err_msg = row_errors.get(row_idx, "Unknown row error")
                pred_heart_probs.append(None)
                pred_hearts.append(None)
                heart_risks.append(None)
                pred_diab_probs.append(None)
                pred_diabs.append(None)
                diab_risks.append(None)
                error_col.append(err_msg)
                results.append({
                    "row_index": row_idx,
                    "image": image_name,
                    "status": "error",
                    "error": err_msg,
                })

        export_df = df.copy()
        export_df["pred_heart_prob"] = pred_heart_probs
        export_df["pred_heart"] = pd.array(pred_hearts, dtype="Int64")
        export_df["heart_risk"] = heart_risks
        export_df["pred_diabetes_prob"] = pred_diab_probs
        export_df["pred_diabetes"] = pd.array(pred_diabs, dtype="Int64")
        export_df["diabetes_risk"] = diab_risks
        if row_errors:
            export_df["error"] = error_col

        orig_name = os.path.basename(csv_file.filename or "batch.csv")
        stem, _ = os.path.splitext(orig_name)
        export_filename = sanitize_download_filename(f"{stem}_predictions.csv")
        export_csv_bytes = export_df.to_csv(index=False).encode("utf-8")

        batch_id = uuid.uuid4().hex
        save_batch_session(
            batch_id,
            {
                "export_csv_bytes": export_csv_bytes,
                "export_filename": export_filename,
                "image_dir": resolved_dir,
                "rows": validated_rows,
            },
        )

        created_at = ""
        try:
            created_at = record_batch_history(
                batch_id=batch_id,
                csv_filename=orig_name,
                export_filename=export_filename,
                export_csv_bytes=export_csv_bytes,
                image_dir=resolved_dir,
                total=len(df),
                succeeded=len(valid_indices),
                failed=len(row_errors),
                summary=summary,
                results=results,
            )
        except Exception as hist_exc:
            print("Batch history save error:", hist_exc)

        return {
            "batch_id": batch_id,
            "created_at": created_at,
            "csv_filename": orig_name,
            "export_filename": export_filename,
            "image_dir": resolved_dir,
            "total": len(df),
            "succeeded": len(valid_indices),
            "failed": len(row_errors),
            "summary": summary,
            "results": results,
        }
    except Exception as exc:
        print("Batch predict error:", exc)
        return {"error": str(exc)}


@app.post("/batch_gradcam")
def batch_gradcam(req: BatchGradcamRequest):
    try:
        if req.batch_id is not None and req.row_index is not None:
            session = get_batch_session(req.batch_id)
            if session is not None:
                row_data = session["rows"].get(req.row_index)
                if row_data is None:
                    return {"error": f"Row {req.row_index} has no valid image/clinical data"}
                image = load_rgb_image_path(row_data["image_path"])
                payload = build_gradcam_payload(
                    image,
                    row_data["bp"],
                    row_data["bmi"],
                    row_data["glucose"],
                    row_data["cholesterol"],
                    row_data["age"],
                    row_data["diabetes"],
                )
                payload["image"] = row_data["image"]
                return payload

            with db_lock, get_db() as conn:
                hist_row = conn.execute(
                    "SELECT image_dir, results_json FROM batch_history WHERE id = ?",
                    (req.batch_id,),
                ).fetchone()
            if hist_row is not None:
                stored_results = json.loads(hist_row["results_json"])
                matched = next(
                    (r for r in stored_results if r.get("row_index") == req.row_index),
                    None,
                )
                if matched is None or matched.get("status") != "ok":
                    return {"error": f"Row {req.row_index} has no valid image/clinical data"}
                resolved_dir = resolve_folder_path(hist_row["image_dir"])
                img_path = resolve_image_in_folder(resolved_dir, matched["image"])
                image = load_rgb_image_path(img_path)
                payload = build_gradcam_payload(
                    image,
                    float(matched["bp"]),
                    float(matched["bmi"]),
                    float(matched["glucose"]),
                    float(matched["cholesterol"]),
                    float(matched["age"]),
                    int(matched["clinical_diabetes"]),
                )
                payload["image"] = matched["image"]
                return payload

        if (
            req.image_dir is None
            or req.image is None
            or req.bp is None
            or req.bmi is None
            or req.glucose is None
            or req.cholesterol is None
            or req.age is None
            or req.diabetes is None
        ):
            return {
                "error": "Batch session expired or missing parameters; provide batch_id+row_index or image_dir+image+clinical parameters"
            }

        resolved_dir = resolve_folder_path(req.image_dir)
        img_path = resolve_image_in_folder(resolved_dir, req.image)
        bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v = validate_clinical_params(
            req.bp, req.bmi, req.glucose, req.cholesterol, req.age, req.diabetes
        )
        image = load_rgb_image_path(img_path)
        payload = build_gradcam_payload(image, bp_v, bmi_v, glucose_v, chol_v, age_v, diab_v)
        payload["image"] = req.image
        return payload
    except Exception as exc:
        print("Batch GradCAM error:", exc)
        return {"error": str(exc)}


@app.get("/batch_export/{batch_id}")
def batch_export(batch_id: str):
    session = get_batch_session(batch_id)
    if session is not None:
        return Response(
            content=session["export_csv_bytes"],
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{session["export_filename"]}"'
            },
        )

    with db_lock, get_db() as conn:
        hist_row = conn.execute(
            "SELECT export_filename, saved_csv_file FROM batch_history WHERE id = ?",
            (batch_id,),
        ).fetchone()

    if hist_row is not None:
        csv_disk_path = os.path.join(EXPORT_HISTORY_DIR, hist_row["saved_csv_file"])
        if os.path.isfile(csv_disk_path):
            with open(csv_disk_path, "rb") as csv_in:
                csv_bytes = csv_in.read()
            safe_name = sanitize_download_filename(hist_row["export_filename"])
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
            )

    raise HTTPException(
        status_code=404,
        detail="Batch session not found or expired. Please run batch prediction again.",
    )


@app.get("/history")
def list_history(mode: str = "all"):
    single_items: list[dict] = []
    batch_items: list[dict] = []

    with db_lock, get_db() as conn:
        single_count = conn.execute("SELECT COUNT(*) FROM single_history").fetchone()[0]
        batch_count = conn.execute("SELECT COUNT(*) FROM batch_history").fetchone()[0]

        if mode in ("all", "single"):
            rows = conn.execute(
                "SELECT * FROM single_history ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            single_items = [format_single_history_row(r) for r in rows]

        if mode in ("all", "batch"):
            rows = conn.execute(
                """
                SELECT id, created_at, csv_filename, export_filename,
                       image_dir, total, succeeded, failed, summary_json
                FROM batch_history
                ORDER BY created_at DESC, rowid DESC
                """
            ).fetchall()
            for r in rows:
                batch_items.append({
                    "batch_id": r["id"],
                    "created_at": r["created_at"],
                    "csv_filename": r["csv_filename"],
                    "export_filename": r["export_filename"],
                    "image_dir": r["image_dir"],
                    "total": r["total"],
                    "succeeded": r["succeeded"],
                    "failed": r["failed"],
                    "summary": json.loads(r["summary_json"]),
                })

    return {
        "single": single_items,
        "batch": batch_items,
        "counts": {
            "single": single_count,
            "batch": batch_count,
        },
    }


@app.get("/history/single/{run_id}")
def get_single_history(run_id: str):
    with db_lock, get_db() as conn:
        row = conn.execute(
            "SELECT * FROM single_history WHERE id = ?", (run_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Single history entry not found")
    return format_single_history_row(row)


@app.get("/history/single/{run_id}/image")
def get_single_history_image(run_id: str):
    with db_lock, get_db() as conn:
        row = conn.execute(
            "SELECT saved_image_file FROM single_history WHERE id = ?", (run_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="History image not found")

    img_path = os.path.join(SINGLE_HISTORY_DIR, row["saved_image_file"])
    if not os.path.isfile(img_path):
        raise HTTPException(status_code=404, detail="Saved image file is missing on disk")
    return FileResponse(img_path, media_type="image/png")


@app.post("/history/single/{run_id}/gradcam")
def single_history_gradcam(run_id: str):
    try:
        with db_lock, get_db() as conn:
            row = conn.execute(
                "SELECT * FROM single_history WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return {"error": "Single history entry not found"}

        img_path = os.path.join(SINGLE_HISTORY_DIR, row["saved_image_file"])
        if not os.path.isfile(img_path):
            return {"error": "Saved image file for this history item is missing"}

        image = load_rgb_image_path(img_path)
        payload = build_gradcam_payload(
            image,
            float(row["bp"]),
            float(row["bmi"]),
            float(row["glucose"]),
            float(row["cholesterol"]),
            float(row["age"]),
            int(row["clinical_diabetes"]),
        )
        payload["image"] = row["image_name"]
        return payload
    except Exception as exc:
        print("Single history GradCAM error:", exc)
        return {"error": str(exc)}


@app.get("/history/batch/{batch_id}")
def get_batch_history(batch_id: str):
    with db_lock, get_db() as conn:
        row = conn.execute(
            "SELECT * FROM batch_history WHERE id = ?", (batch_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Batch history entry not found")

    return {
        "batch_id": row["id"],
        "created_at": row["created_at"],
        "csv_filename": row["csv_filename"],
        "export_filename": row["export_filename"],
        "image_dir": row["image_dir"],
        "total": row["total"],
        "succeeded": row["succeeded"],
        "failed": row["failed"],
        "summary": json.loads(row["summary_json"]),
        "results": json.loads(row["results_json"]),
    }


@app.delete("/history/{mode}/{item_id}")
def delete_history_entry(mode: str, item_id: str):
    if mode == "single":
        with db_lock, get_db() as conn:
            row = conn.execute(
                "SELECT saved_image_file FROM single_history WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="History entry not found")
            conn.execute("DELETE FROM single_history WHERE id = ?", (item_id,))
        safe_remove_file(os.path.join(SINGLE_HISTORY_DIR, row["saved_image_file"]))
        return {"ok": True}

    if mode == "batch":
        with db_lock, get_db() as conn:
            row = conn.execute(
                "SELECT saved_csv_file FROM batch_history WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Batch history entry not found")
            conn.execute("DELETE FROM batch_history WHERE id = ?", (item_id,))
        with batch_store_lock:
            batch_store.pop(item_id, None)
        safe_remove_file(os.path.join(EXPORT_HISTORY_DIR, row["saved_csv_file"]))
        return {"ok": True}

    raise HTTPException(status_code=400, detail="Invalid history mode")


@app.delete("/history/{mode}")
def clear_history_entries(mode: str):
    if mode not in ("single", "batch", "all"):
        raise HTTPException(status_code=400, detail="Invalid history mode")

    single_files: list[str] = []
    batch_files: list[str] = []

    with db_lock, get_db() as conn:
        if mode in ("single", "all"):
            rows = conn.execute("SELECT saved_image_file FROM single_history").fetchall()
            single_files = [r["saved_image_file"] for r in rows]
            conn.execute("DELETE FROM single_history")

        if mode in ("batch", "all"):
            rows = conn.execute("SELECT saved_csv_file FROM batch_history").fetchall()
            batch_files = [r["saved_csv_file"] for r in rows]
            conn.execute("DELETE FROM batch_history")

    if mode in ("batch", "all"):
        with batch_store_lock:
            batch_store.clear()

    for fname in single_files:
        safe_remove_file(os.path.join(SINGLE_HISTORY_DIR, fname))
    for fname in batch_files:
        safe_remove_file(os.path.join(EXPORT_HISTORY_DIR, fname))

    return {"ok": True}