import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ================== CONFIG ==================
BASE_DIR = "IDRiD_Dataset"

TEST_CSV  = os.path.join(BASE_DIR, "test.csv")
TEST_IMG_DIR  = os.path.join(BASE_DIR, "test")

MODEL_PATH = "multimodal_20261204-102712.pth"

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE = 224
batch_size = 32
num_workers = 4


# ================== DATASET ==================
class MultimodalDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row["image"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        clinical = torch.tensor([
            row["bp"],
            row["bmi"],
            row["glucose"],
            row["cholesterol"],
            row["age"],
            row["diabetes"]
        ], dtype=torch.float32)

        label_heart = torch.tensor(row["label_heart"], dtype=torch.float32)
        label_diabetes = torch.tensor(row["label_diabetes"], dtype=torch.float32)

        return image, clinical, label_heart, label_diabetes


# ================== MODEL ==================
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

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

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
        B, C, H, W = x.shape

        x = x.view(B, C, -1).permute(0, 2, 1)
        x = self.transformer(x)
        x = x.mean(dim=1)

        clinical_feat = self.clinical_net(clinical)

        combined = torch.cat([x, clinical_feat], dim=1)
        weights = self.attention(combined)
        combined = combined * weights

        fused = self.fusion(combined)

        return self.out_heart(fused), self.out_diabetes(fused)


# ================== CM PLOT ==================
def pretty_cm(cm, name):
    print(f"\n===== {name} CONFUSION MATRIX =====")
    print("           Pred No   Pred Yes")
    print(f"Actual No   {cm[0][0]:<8}     {cm[0][1]:<8}")
    print(f"Actual Yes  {cm[1][0]:<8}     {cm[1][1]:<8}")

def plot_cm(cm, title, filename):
    labels = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")

    threshold = cm.max() / 2.0

    for i in range(2):
        for j in range(2):
            value = cm[i][j]
            color = "white" if value > threshold else "black"
            text = f"{labels[i][j]}\n{value}"

            ax.text(j, i, text,
                    ha="center", va="center",
                    fontsize=12, color=color)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No", "Yes"])
    ax.set_yticklabels(["No", "Yes"])

    plt.colorbar(im)
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()


# ================== ROC ==================
def plot_roc(y_true, y_prob, title, filename):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()

    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()

    return roc_auc


# ================== METRICS GRAPH ==================
def plot_metrics(y_true, y_pred, title, filename):

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)

    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [acc, precision, recall, f1]

    plt.figure()
    bars = plt.bar(metrics, values)

    # Put text INSIDE bars
    for bar, v in zip(bars, values):
        height = bar.get_height()

        # If bar is tall → white text inside
        if height > 0.5:
            color = "white"
            y_pos = height - 0.05
        else:
            color = "black"
            y_pos = height + 0.02

        plt.text(bar.get_x() + bar.get_width()/2,
                 y_pos,
                 f"{v:.4f}",
                 ha='center',
                 va='center',
                 color=color,
                 fontsize=10,
                 fontweight='bold')

    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title(title)

    plt.savefig(os.path.join(RESULTS_DIR, filename),
                dpi=300, bbox_inches='tight')
    plt.close()


# ================== MAIN ==================
@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)
    print("Loading model:", MODEL_PATH)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    test_loader = DataLoader(
        MultimodalDataset(TEST_CSV, TEST_IMG_DIR, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    model = MultimodalModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds_h, all_labels_h, all_probs_h = [], [], []
    all_preds_d, all_labels_d, all_probs_d = [], [], []

    pbar = tqdm(test_loader, desc="Testing", leave=True)

    bce = nn.BCEWithLogitsLoss()

    total = 0
    correct = 0
    total_loss = 0

    for images, clinical, heart, diabetes in pbar:
        images = images.to(device)
        clinical = clinical.to(device)

        heart = heart.to(device).unsqueeze(1)
        diabetes = diabetes.to(device).unsqueeze(1)

        out_h, out_d = model(images, clinical)

        # LOSS
        loss = bce(out_h, heart) + bce(out_d, diabetes)
        total_loss += loss.item()

        # PROBS + PREDS
        probs_h = torch.sigmoid(out_h).cpu().numpy()
        probs_d = torch.sigmoid(out_d).cpu().numpy()

        preds_h = (probs_h > 0.5).astype(int)
        preds_d = (probs_d > 0.5).astype(int)

        # store for metrics
        all_preds_h.extend(preds_h.flatten())
        all_labels_h.extend(heart.cpu().numpy().flatten())
        all_probs_h.extend(probs_h.flatten())

        all_preds_d.extend(preds_d.flatten())
        all_labels_d.extend(diabetes.cpu().numpy().flatten())
        all_probs_d.extend(probs_d.flatten())

        # ACC
        correct += (preds_h.flatten() == heart.cpu().numpy().flatten()).sum()
        correct += (preds_d.flatten() == diabetes.cpu().numpy().flatten()).sum()
        total += len(preds_h.flatten()) * 2

        # LIVE DISPLAY (like training)
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct/total:.4f}"
        })

    print(f"\nTest Loss: {total_loss/len(test_loader):.4f} | Test Acc: {correct/total:.4f}")

    # ================== CM ==================
    cm_h = confusion_matrix(all_labels_h, all_preds_h)
    cm_d = confusion_matrix(all_labels_d, all_preds_d)

    pretty_cm(cm_h, "HEART")
    pretty_cm(cm_d, "DIABETES")

    plot_cm(cm_h, "Confusion Matrix - Heart", "cm_heart.png")
    plot_cm(cm_d, "Confusion Matrix - Diabetes", "cm_diabetes.png")

    print("\n===== HEART REPORT =====")
    print(classification_report(all_labels_h, all_preds_h, digits=4))

    print("\n===== DIABETES REPORT =====")
    print(classification_report(all_labels_d, all_preds_d, digits=4))

    # ================== ROC ==================
    auc_h = plot_roc(all_labels_h, all_probs_h,
                     "ROC Curve - Heart", "roc_heart.png")

    auc_d = plot_roc(all_labels_d, all_probs_d,
                     "ROC Curve - Diabetes", "roc_diabetes.png")

    print(f"AUC Heart: {auc_h:.4f}")
    print(f"AUC Diabetes: {auc_d:.4f}")

    # ================== METRICS ==================
    plot_metrics(all_labels_h, all_preds_h,
                 "Metrics - Heart", "metrics_heart.png")

    plot_metrics(all_labels_d, all_preds_d,
                 "Metrics - Diabetes", "metrics_diabetes.png")

    print(f"\nAll results saved in '{RESULTS_DIR}/' folder")


if __name__ == "__main__":
    main()